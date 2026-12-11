import { useEffect, useRef, useState } from 'react'
import soundLibrary from './data/sound-library.json'

const EXAMPLES = [
  'A distant train passing through a misty forest at dawn',
  'Warm vinyl crackle, soft rain, and a cozy room at night',
  'A cinematic spaceship launch with a deep engine rumble',
]

const CATEGORY_LIBRARY = Object.fromEntries(
  soundLibrary.categories.map((category) => [category.id, category]),
)

const MODEL_LABEL = 'Stable Audio 3 Small SFX'
const REMOTE_AUDIO_API_BASE_URL = (import.meta.env.VITE_AUDIO_API_BASE_URL || '').replace(/\/+$/, '')
const USE_REMOTE_AUDIO_API = Boolean(REMOTE_AUDIO_API_BASE_URL)

async function readGradioResult(response) {
  if (!response.body) throw new Error('The Hugging Face generation stream is unavailable.')

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { value, done } = await reader.read()
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done })
    const blocks = buffer.split(/\r?\n\r?\n/)
    buffer = blocks.pop() || ''

    for (const block of blocks) {
      const event = block.match(/^event:\s*(.+)$/m)?.[1]?.trim()
      const dataLine = block.match(/^data:\s*(.*)$/m)?.[1]?.trim()
      if (!dataLine) continue

      let data = dataLine
      try {
        data = JSON.parse(dataLine)
      } catch {
        // Some Gradio status events contain plain text.
      }

      if (event === 'error') {
        throw new Error(
          typeof data === 'string'
            ? data
            : data?.error || 'Hugging Face GPU request failed. Your ZeroGPU quota may be exhausted; try again after it resets.',
        )
      }
      if (event === 'complete') return data
    }

    if (done) break
  }

  throw new Error('The Hugging Face Space ended without returning audio.')
}

function resolveGradioAudioUrl(result) {
  const candidate = Array.isArray(result) ? result[0] : result
  if (typeof candidate === 'string') {
    if (candidate.startsWith('data:') || candidate.startsWith('http')) return candidate
    return `${REMOTE_AUDIO_API_BASE_URL}/file=${candidate}`
  }
  if (candidate?.url) return candidate.url
  if (candidate?.path) {
    return candidate.path.startsWith('http')
      ? candidate.path
      : `${REMOTE_AUDIO_API_BASE_URL}/file=${candidate.path}`
  }
  if (candidate?.data) return `data:audio/wav;base64,${candidate.data}`
  throw new Error('Hugging Face returned no audio file.')
}

async function generateDirectWithHuggingFace(payload) {
  const startResponse = await fetch(`${REMOTE_AUDIO_API_BASE_URL}/gradio_api/call/generate_audio`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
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

  if (!startResponse.ok) {
    throw new Error(`Hugging Face request failed (${startResponse.status}).`)
  }

  const { event_id: eventId } = await startResponse.json()
  if (!eventId) throw new Error('Hugging Face did not return a generation event.')

  const resultResponse = await fetch(`${REMOTE_AUDIO_API_BASE_URL}/gradio_api/call/generate_audio/${eventId}`)
  if (!resultResponse.ok) {
    throw new Error(`Hugging Face result request failed (${resultResponse.status}).`)
  }

  const result = await readGradioResult(resultResponse)
  const audioResponse = await fetch(resolveGradioAudioUrl(result))
  if (!audioResponse.ok) throw new Error('Hugging Face returned an unavailable audio file.')
  return audioResponse.blob()
}

const wait = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds))

async function generateWithVercelProxy(payload) {
  const startResponse = await fetch('/api/generate-start', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })

  const startBody = await startResponse.json().catch(() => ({}))
  if (!startResponse.ok) {
    throw new Error(startBody.detail || 'Vercel could not start the Hugging Face request.')
  }
  if (!startBody.event_id) throw new Error('Hugging Face did not return a generation event.')

  const deadline = Date.now() + 180_000
  while (Date.now() < deadline) {
    const statusResponse = await fetch(`/api/generate-status?event_id=${encodeURIComponent(startBody.event_id)}`, {
      cache: 'no-store',
    })
    const statusBody = await statusResponse.json().catch(() => ({}))

    if (!statusResponse.ok) {
      throw new Error(statusBody.detail || 'Vercel could not read the Hugging Face request.')
    }
    if (statusBody.status === 'error') {
      throw new Error(statusBody.detail || 'Hugging Face generation failed.')
    }
    if (statusBody.status === 'complete') {
      const audioResponse = await fetch(resolveGradioAudioUrl(statusBody.data))
      if (!audioResponse.ok) throw new Error('Hugging Face returned an unavailable audio file.')
      return audioResponse.blob()
    }

    await wait(1500)
  }

  throw new Error('Audio generation timed out. The Hugging Face GPU may be busy; please try again.')
}

async function generateWithHuggingFace(payload) {
  // Local development can call the public Space directly. Production uses the
  // Vercel proxy so the Hugging Face token never reaches the browser.
  return import.meta.env.PROD
    ? generateWithVercelProxy(payload)
    : generateDirectWithHuggingFace(payload)
}

function SparkIcon() {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true">
      <path d="m12 2 1.75 6.25L20 10l-6.25 1.75L12 18l-1.75-6.25L4 10l6.25-1.75L12 2Z" />
      <path d="m19 16 .7 2.3L22 19l-2.3.7L19 22l-.7-2.3L16 19l2.3-.7L19 16Z" />
    </svg>
  )
}

function DownloadIcon() {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true">
      <path d="M12 3v11m0 0 4-4m-4 4-4-4M5 20h14" />
    </svg>
  )
}

function PlayIcon({ playing = false }) {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true">
      {playing ? <path d="M8 5v14M16 5v14" /> : <path d="m9 5 10 7-10 7V5Z" />}
    </svg>
  )
}

function VolumeIcon({ muted = false }) {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true">
      <path d="M4 10v4h4l5 4V6l-5 4H4Z" />
      {muted ? <path d="m17 9 4 6m0-6-4 6" /> : <path d="M17 9.5a4 4 0 0 1 0 5" />}
    </svg>
  )
}

function Waveform({ active = false, bars = 42 }) {
  return (
    <div className={`waveform ${active ? 'waveform--active' : ''}`} aria-hidden="true">
      {Array.from({ length: bars }, (_, index) => (
        <i key={index} style={{ '--bar': `${18 + ((index * 37) % 66)}%` }} />
      ))}
    </div>
  )
}

function downloadNameFor(label) {
  const safeLabel = label?.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '')
  return safeLabel ? `${safeLabel}.wav` : 'sonic-forge.wav'
}

function formatTime(value) {
  const totalSeconds = Math.max(0, Math.floor(Number(value) || 0))
  const minutes = Math.floor(totalSeconds / 60)
  const seconds = String(totalSeconds % 60).padStart(2, '0')
  return `${minutes}:${seconds}`
}

function AudioPlayer({ item }) {
  const audioRef = useRef(null)
  const [isPlaying, setIsPlaying] = useState(false)
  const [currentTime, setCurrentTime] = useState(0)
  const [audioDuration, setAudioDuration] = useState(item.duration)
  const [volume, setVolume] = useState(1)

  function togglePlayback() {
    if (!audioRef.current) return
    if (audioRef.current.paused) {
      audioRef.current.play()
      setIsPlaying(true)
    } else {
      audioRef.current.pause()
      setIsPlaying(false)
    }
  }

  function seek(event) {
    const nextTime = Number(event.target.value)
    if (audioRef.current) audioRef.current.currentTime = nextTime
    setCurrentTime(nextTime)
  }

  function changeVolume(event) {
    const nextVolume = Number(event.target.value)
    setVolume(nextVolume)
    if (audioRef.current) audioRef.current.volume = nextVolume
  }

  const progress = audioDuration ? `${(currentTime / audioDuration) * 100}%` : '0%'

  return (
    <div className="custom-audio-player">
      <button className="player-play-button" type="button" onClick={togglePlayback} aria-label={isPlaying ? 'Pause audio' : 'Play audio'}>
        <PlayIcon playing={isPlaying} />
      </button>
      <div className="player-track">
        <input
          className="player-progress"
          type="range"
          min="0"
          max={audioDuration || item.duration}
          step="0.01"
          value={Math.min(currentTime, audioDuration || item.duration)}
          onChange={seek}
          aria-label="Seek through audio"
          style={{ '--progress': progress }}
        />
        <div className="player-time"><span>{formatTime(currentTime)}</span><span>{formatTime(audioDuration)}</span></div>
      </div>
      <label className="volume-control" title="Volume">
        <VolumeIcon muted={volume === 0} />
        <input type="range" min="0" max="1" step="0.05" value={volume} onChange={changeVolume} aria-label="Audio volume" />
      </label>
      <audio
        ref={audioRef}
        src={item.url}
        preload="metadata"
        onLoadedMetadata={(event) => setAudioDuration(event.currentTarget.duration || item.duration)}
        onTimeUpdate={(event) => setCurrentTime(event.currentTarget.currentTime)}
        onEnded={() => { setIsPlaying(false); setCurrentTime(0) }}
        aria-label={`${item.title} audio`}
      />
    </div>
  )
}

export default function App() {
  const [prompt, setPrompt] = useState('')
  const [category, setCategory] = useState('prompt')
  const [subItem, setSubItem] = useState('')
  const [duration, setDuration] = useState(7)
  const [negativePrompt, setNegativePrompt] = useState('')
  const [steps, setSteps] = useState(8)
  const [cfgScale, setCfgScale] = useState(1)
  const [seed, setSeed] = useState(-1)
  const [samplerType, setSamplerType] = useState('pingpong')
  const [chunkedDecode, setChunkedDecode] = useState(true)
  const [durationPadding, setDurationPadding] = useState(6)
  const [apgScale, setApgScale] = useState(1)
  const [generatedAudios, setGeneratedAudios] = useState([])
  const [isGenerating, setIsGenerating] = useState(false)
  const [error, setError] = useState('')
  const generatedAudiosRef = useRef([])

  useEffect(() => () => {
    generatedAudiosRef.current.forEach((item) => URL.revokeObjectURL(item.url))
  }, [])

  function chooseExample(example) {
    setCategory('prompt')
    setSubItem('')
    setPrompt(example)
    setError('')
  }

  function chooseCategory(nextCategory) {
    const nextCategoryData = CATEGORY_LIBRARY[nextCategory]
    const nextItems = nextCategoryData.items
    setCategory(nextCategory)
    setSubItem(nextItems[0]?.id || '')
    if (nextCategoryData.recommendedDuration) setDuration(nextCategoryData.recommendedDuration)
    setError('')
  }

  async function generateAudio(event) {
    event.preventDefault()
    const trimmedPrompt = prompt.trim()
    const selectedCategory = CATEGORY_LIBRARY[category]
    const selectedSound = selectedCategory.items.find((item) => item.id === subItem)
    const routing = soundLibrary.settings.generationRouting
    const isSpeechCategory = routing.speech.categories.includes(category)
    const soundPrompt = selectedSound?.prompt
    const categoryPrompt = selectedSound
      ? `${soundPrompt}${['numbers', 'alphabet'].includes(category) ? `. ${soundLibrary.settings.spokenSoundInstruction}` : ''}`
      : ''
    // A typed prompt is a complete custom request. Do not silently combine it
    // with the previously selected library item (for example, Lion + Puppy).
    // The selected library sound is used only when the text box is empty.
    const hasCustomPrompt = Boolean(trimmedPrompt)
    const basePrompt = hasCustomPrompt ? trimmedPrompt : categoryPrompt
    const realismPrompt = isSpeechCategory ? '' : soundLibrary.settings.soundEffectPromptPrefix
    const finalPrompt = hasCustomPrompt
      ? `${trimmedPrompt}${realismPrompt ? `. ${realismPrompt}` : ''}`
      : basePrompt
        ? `${realismPrompt ? `${realismPrompt} ` : ''}${basePrompt}`
        : basePrompt
    const defaultNegativePrompt = isSpeechCategory ? '' : soundLibrary.settings.soundEffectNegativePrompt

    if (finalPrompt.length < 3) {
      setError('Choose a category sound or describe the sound you want.')
      return
    }

    setError('')
    setIsGenerating(true)
    try {
      const generationPayload = {
        prompt: finalPrompt,
        negative_prompt: negativePrompt.trim() || defaultNegativePrompt || null,
        duration: Number(duration),
        steps: Number(steps),
        cfg_scale: Number(cfgScale),
        seed: Number(seed),
        sampler_type: samplerType,
        chunked_decode: chunkedDecode,
        duration_padding_sec: Number(durationPadding),
        apg_scale: Number(apgScale),
      }

      let audioBlob
      if (USE_REMOTE_AUDIO_API) {
        audioBlob = await generateWithHuggingFace(generationPayload)
      } else {
        const response = await fetch('/api/generate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(generationPayload),
        })

        if (!response.ok) {
          let message = 'The model could not generate audio.'
          try {
            const body = await response.json()
            message = body.detail || message
          } catch {
            // Keep the friendly fallback when the server does not return JSON.
          }
          throw new Error(message)
        }
        audioBlob = await response.blob()
      }

      const nextUrl = URL.createObjectURL(audioBlob)
      const nextAudio = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2)}`,
        url: nextUrl,
        title: hasCustomPrompt ? 'Custom sound' : selectedSound?.label || 'Generated sound',
        descriptor: hasCustomPrompt
          ? 'Custom prompt sound'
          : selectedSound
          ? `${selectedCategory.label} · ${selectedSound.label}`
          : 'Custom prompt sound',
        downloadName: downloadNameFor(hasCustomPrompt ? '' : selectedSound?.label),
        duration: Number(duration),
        modelLabel: MODEL_LABEL,
      }
      generatedAudiosRef.current = [nextAudio, ...generatedAudiosRef.current]
      setGeneratedAudios((previousAudios) => [nextAudio, ...previousAudios])
    } catch (generationError) {
      setError(
        generationError instanceof TypeError
          ? USE_REMOTE_AUDIO_API
            ? 'Cannot reach the Hugging Face audio Space. Check the Vercel API URL and Space status.'
            : 'Cannot reach the model API. Start the app with npm run dev from the project root.'
          : generationError.message || 'Could not reach the generation server.',
      )
    } finally {
      setIsGenerating(false)
    }
  }

  const activeCategory = CATEGORY_LIBRARY[category]
  const activeSound = activeCategory.items.find((item) => item.id === subItem)

  return (
    <main className="app-shell">
      <div className="ambient ambient--one" />
      <div className="ambient ambient--two" />

      <nav className="topbar">
        <a className="brand" href="/" aria-label="Sonic Forge home">
          <span className="brand-mark"><SparkIcon /></span>
          <span>sonic<span className="brand-accent">forge</span></span>
        </a>
        <div className="model-pill"><span className="status-dot" /> {USE_REMOTE_AUDIO_API ? 'remote model' : 'local model'} <b>small sfx</b></div>
      </nav>

      <section className="hero">
        {/* <p className="kicker"><span /> TEXT TO SOUND <span /></p>
        <h1>Turn a thought<br /><em>into sound.</em></h1>
        <p className="hero-copy">Describe a moment, texture, or atmosphere.<br className="desktop-only" /> Sonic Forge will make it audible.</p> */}
      </section>

      <section className="workspace">
        <form className="composer-card" onSubmit={generateAudio}>
          <div className="composer-grid">
            <div className="prompt-column">
              <div className="card-heading">
                <div>
                  <p className="field-label">01 <span>your sound</span></p>
                  <h2>What should we hear?</h2>
                </div>
                <span className="input-hint">{prompt.length}/1000</span>
              </div>

              <div className="category-picker">
                <div className="category-picker-topline">
                  <p className="field-label">02 <span>sound library</span></p>
                </div>
                <div className="category-controls">
                  <label className="select-field">
                    <span>category</span>
                    <select aria-label="Select a category" value={category} onChange={(event) => chooseCategory(event.target.value)}>
                      {Object.entries(CATEGORY_LIBRARY).map(([value, data]) => (
                        <option value={value} key={value}>{data.label}</option>
                      ))}
                    </select>
                  </label>
                  {category === 'prompt' ? (
                    <div className="category-help">Keep it free-form, or choose a category to browse sounds.</div>
                  ) : (
                    <label className="select-field">
                      <span>sound</span>
                      <select aria-label={`Select a ${CATEGORY_LIBRARY[category].label.toLowerCase()} sound`} value={subItem} onChange={(event) => { setSubItem(event.target.value); setError('') }}>
                        {CATEGORY_LIBRARY[category].items.map((item) => (
                          <option value={item.id} key={item.id}>{item.label}</option>
                        ))}
                      </select>
                    </label>
                  )}
                </div>
                {activeCategory.items.length > 0 && (
                  <p className="category-preview"><span>SELECTED SOUND</span> {activeSound?.label}{prompt.trim() ? ' · custom prompt will be used instead' : ''}</p>
                )}
                <div className="category-footer">
                  <p className="category-description">{activeCategory.description}</p>
                </div>
              </div>

              <textarea
                value={prompt}
                onChange={(event) => {
                  setPrompt(event.target.value)
                  if (error) setError('')
                }}
                placeholder={category === 'prompt' ? 'e.g. soft thunder rolling over a quiet ocean...' : 'Type a full prompt to override the selected library sound...'}
                maxLength={1000}
                rows={7}
                aria-label="Describe the sound to generate"
              />

              <div className="examples" aria-label="Prompt examples">
                <span>TRY ONE</span>
                {EXAMPLES.map((example) => (
                  <button type="button" key={example} onClick={() => chooseExample(example)}>{example}</button>
                ))}
              </div>
            </div>

            <div className="controls-column">
              <div className="controls-title">
                <p className="field-label">03 <span>model controls</span></p>
                {/* <span>Stable Audio 3 Small Music</span> */}
              </div>

              <section className="advanced-controls" aria-labelledby="model-controls-heading">
                <div className="advanced-heading">
                  <p className="field-label" id="model-controls-heading">generation <span>settings</span></p>
                  {/* <span>prompt + sampler</span> */}
                </div>
                <div className="advanced-grid advanced-grid--single">
                  <label className="advanced-field">
                    <span>negative prompt <small>avoid these qualities</small></span>
                    <input type="text" maxLength="1000" value={negativePrompt} onChange={(event) => setNegativePrompt(event.target.value)} placeholder="Default: music, melody, speech, synthetic tones, distortion" aria-label="Negative prompt" />
                  </label>
                </div>
                <div className="advanced-grid advanced-grid--three">
                  <label className="advanced-field">
                    <span>steps <small>1–64</small></span>
                    <input type="number" min="1" max="64" step="1" value={steps} onChange={(event) => setSteps(Math.min(64, Math.max(1, Number(event.target.value) || 1)))} aria-label="Diffusion steps" />
                  </label>
                  <label className="advanced-field">
                    <span>guidance <small>CFG</small></span>
                    <input type="number" min="0" max="20" step="0.1" value={cfgScale} onChange={(event) => setCfgScale(Math.min(20, Math.max(0, Number(event.target.value) || 0)))} aria-label="Classifier-free guidance scale" />
                  </label>
                  <label className="advanced-field">
                    <span>seed <small>-1 random</small></span>
                    <input type="number" min="-1" max="2147483647" step="1" value={seed} onChange={(event) => setSeed(Math.max(-1, Number(event.target.value) || -1))} aria-label="Random seed" />
                  </label>
                </div>
                <div className="advanced-grid advanced-grid--three">
                  <label className="advanced-field">
                    <span>sampler</span>
                    <select value={samplerType} onChange={(event) => setSamplerType(event.target.value)} aria-label="Sampler type">
                      <option value="pingpong">Ping-pong</option>
                      <option value="euler">Euler</option>
                      <option value="rk4">RK4</option>
                      <option value="dpmpp">DPM++</option>
                    </select>
                  </label>
                  <label className="advanced-field">
                    <span>duration padding <small>sec</small></span>
                    <input type="number" min="0" max="20" step="0.5" value={durationPadding} onChange={(event) => setDurationPadding(Math.min(20, Math.max(0, Number(event.target.value) || 0)))} aria-label="Duration padding in seconds" />
                  </label>
                  <label className="advanced-field">
                    <span>APG scale <small>0–2</small></span>
                    <input type="number" min="0" max="2" step="0.1" value={apgScale} onChange={(event) => setApgScale(Math.min(2, Math.max(0, Number(event.target.value) || 0)))} aria-label="Adaptive projected guidance scale" />
                  </label>
                </div>
                <label className="chunked-toggle">
                  <input type="checkbox" checked={chunkedDecode} onChange={(event) => setChunkedDecode(event.target.checked)} />
                  <span className="toggle-track"><i /></span>
                  <span><b>Chunked decode</b><small>lower peak VRAM during decoding</small></span>
                </label>
              </section>

              <div className="control-row">
                <div className="duration-control">
                  <div className="control-topline">
                    <p className="field-label">04 <span>duration</span></p>
                    <label className="duration-value">
                      <input type="number" min="1" max="120" step="1" value={duration} onChange={(event) => setDuration(Math.min(120, Math.max(1, Number(event.target.value) || 1)))} aria-label="Duration in seconds" />
                      <span>sec</span>
                    </label>
                  </div>
                  <input className="duration-slider" type="range" min="1" max="120" step="1" value={duration} onChange={(event) => setDuration(Number(event.target.value))} aria-label="Duration slider" style={{ '--progress': `${((duration - 1) / 119) * 100}%` }} />
                  <div className="slider-labels"><span>1 sec</span><span>120 sec</span></div>
                </div>

              </div>

              <button className="generate-button" type="submit" disabled={isGenerating}>
                <span className={isGenerating ? 'button-spinner' : 'button-spark'}>{isGenerating ? '' : <SparkIcon />}</span>
                {isGenerating ? 'Generating sound...' : 'Generate sound'}
                {!isGenerating && <span className="button-arrow">↗</span>}
              </button>

              {error && <p className="error-message" role="alert">{error}</p>}
            </div>
          </div>
        </form>

        <section className="history-card">
          <div className="history-heading">
            <p className="field-label">05 <span>generated audio</span></p>
            <span className="history-count">{generatedAudios.length} {generatedAudios.length === 1 ? 'file' : 'files'}</span>
          </div>

          {generatedAudios.length > 0 ? (
            <div className="history-list">
              {generatedAudios.map((item, index) => (
                <article className="history-item" key={item.id}>
                  <div className="history-item-heading">
                    <div className="sound-icon"><Waveform active={index === 0} bars={10} /></div>
                    <div className="result-copy"><h3>{item.title}</h3><p>{item.duration}s · WAV · 44.1 kHz stereo</p></div>
                    {index === 0 && <span className="ready-label"><span className="status-dot" /> latest</span>}
                  </div>
                  <p className="generated-prompt">{item.descriptor} · {item.modelLabel}</p>
                  <AudioPlayer item={item} />
                  <a className="download-button" href={item.url} download={item.downloadName}><DownloadIcon /> Download {item.downloadName} <span>↓</span></a>
                </article>
              ))}
            </div>
          ) : (
            <div className="result-empty">
              <div className="empty-orbit"><div className="empty-center"><SparkIcon /></div></div>
              <h3>Your generated audio will appear here</h3>
              <p>Generate a sound to build your downloadable audio list.</p>
            </div>
          )}
        </section>
      </section>
    </main>
  )
}
