const HF_SPACE_URL = 'https://vivekvaland21-audio-generation.hf.space'

export default async function handler(request, response) {
  if (request.method !== 'POST') {
    return response.status(405).json({ detail: 'Only POST is supported.' })
  }

  const token = process.env.HF_TOKEN
  if (!token) {
    return response.status(500).json({ detail: 'HF_TOKEN is missing from Vercel environment variables.' })
  }

  try {
    const payload = request.body || {}
    const upstreamResponse = await fetch(`${HF_SPACE_URL}/gradio_api/call/generate_audio`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${token}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        data: [
          payload.prompt,
          payload.negative_prompt || '',
          payload.duration,
          payload.steps,
          payload.cfg_scale,
          payload.seed,
          payload.sampler_type,
          payload.duration_padding_sec,
          payload.apg_scale,
          payload.chunked_decode,
        ],
      }),
    })

    const result = await upstreamResponse.json()
    return response.status(upstreamResponse.ok ? 200 : 502).json(result)
  } catch (error) {
    return response.status(502).json({ detail: `Could not reach Hugging Face: ${error.message}` })
  }
}
