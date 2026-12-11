const HF_SPACE_URL = 'https://vivekvaland21-audio-generation.hf.space'
export const maxDuration = 9

function parseEvent(block) {
  const event = block.match(/^event:\s*(.+)$/m)?.[1]?.trim()
  const dataLine = block.match(/^data:\s*(.*)$/m)?.[1]?.trim()
  if (!dataLine) return null

  let data = dataLine
  try {
    data = JSON.parse(dataLine)
  } catch {
    // Some Gradio status events contain plain text.
  }
  return { event, data }
}

export default async function handler(request, response) {
  if (request.method !== 'GET') {
    return response.status(405).json({ detail: 'Only GET is supported.' })
  }

  const token = process.env.HF_TOKEN
  const eventId = request.query?.event_id
  if (!token) return response.status(500).json({ detail: 'HF_TOKEN is missing from Vercel environment variables.' })
  if (!eventId) return response.status(400).json({ detail: 'event_id is required.' })

  const controller = new AbortController()
  const timeout = setTimeout(() => controller.abort(), 8000)

  try {
    const upstreamResponse = await fetch(
      `${HF_SPACE_URL}/gradio_api/call/generate_audio/${encodeURIComponent(eventId)}`,
      {
        headers: {
          Accept: 'text/event-stream',
          Authorization: `Bearer ${token}`,
        },
        signal: controller.signal,
      },
    )

    if (!upstreamResponse.ok) {
      return response.status(502).json({ detail: `Hugging Face returned ${upstreamResponse.status}.` })
    }

    const reader = upstreamResponse.body?.getReader()
    if (!reader) return response.status(200).json({ status: 'processing' })

    const decoder = new TextDecoder()
    let buffer = ''

    while (true) {
      const { value, done } = await reader.read()
      buffer += decoder.decode(value || new Uint8Array(), { stream: !done })
      const blocks = buffer.split(/\r?\n\r?\n/)
      buffer = blocks.pop() || ''

      for (const block of blocks) {
        const parsed = parseEvent(block)
        if (!parsed) continue
        if (parsed.event === 'complete') return response.status(200).json({ status: 'complete', data: parsed.data })
        if (parsed.event === 'error') {
          return response.status(200).json({
            status: 'error',
            detail: typeof parsed.data === 'string' ? parsed.data : parsed.data?.error || 'Hugging Face generation failed.',
          })
        }
      }

      if (done) break
    }

    return response.status(200).json({ status: 'processing' })
  } catch (error) {
    if (error.name === 'AbortError') return response.status(200).json({ status: 'processing' })
    return response.status(502).json({ detail: `Could not read Hugging Face status: ${error.message}` })
  } finally {
    clearTimeout(timeout)
  }
}
