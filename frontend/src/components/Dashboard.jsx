import { useEffect, useRef, useState } from 'react'
import { motion } from 'framer-motion'
import {
  BarChart3,
  Camera,
  CheckCircle2,
  ClipboardList,
  Download,
  Image as ImageIcon,
  Loader2,
  LogOut,
  Square,
  Trash2,
  Upload,
} from 'lucide-react'

const DEFAULT_CATEGORIES = [
  { key: 'plastic', name: 'Plastic', bin_name: 'Blue Bin — Recyclable Plastics', disposal_tip: 'Rinse containers and flatten bottles before placing in the blue recycling bin.' },
  { key: 'paper', name: 'Paper', bin_name: 'Yellow Bin — Paper & Print', disposal_tip: 'Keep dry and clean. Avoid mixing food-stained paper with recyclable paper.' },
  { key: 'cardboard', name: 'Cardboard', bin_name: 'Amber Bin — Corrugated & Boxes', disposal_tip: 'Flatten boxes completely and remove packing tape or foam inserts.' },
  { key: 'metal', name: 'Metal', bin_name: 'Cyan Bin — Metal & Cans', disposal_tip: 'Empty and rinse aluminum or steel cans; tuck sharp lids inside.' },
  { key: 'glass', name: 'Glass', bin_name: 'Teal Bin — Glass Bottles & Jars', disposal_tip: 'Rinse jars and bottles; remove metal caps and avoid breaking glass.' },
  { key: 'organic', name: 'Organic', bin_name: 'Green Bin — Compost / Biodegradable', disposal_tip: 'Place food scraps and biodegradable waste in the green compost bin.' },
]

export default function Dashboard({ user, onLogout }) {
  const [activeTab, setActiveTab] = useState('upload')
  const [health, setHealth] = useState({ status: 'checking', weights: null })
  const [categories, setCategories] = useState(DEFAULT_CATEGORIES)
  const [history, setHistory] = useState({
    summary: { total_items: 0, avg_inference_ms: 0, by_category: {} },
    items: [],
  })

  const [confidence, setConfidence] = useState(0.25)
  const [selectedFiles, setSelectedFiles] = useState([])
  const [previewUrl, setPreviewUrl] = useState('')
  const [dragging, setDragging] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [batchResults, setBatchResults] = useState([])

  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const streamRef = useRef(null)
  const timerRef = useRef(null)
  const [cameraActive, setCameraActive] = useState(false)
  const [liveResult, setLiveResult] = useState(null)
  const [cameraError, setCameraError] = useState('')
  const fileInputRef = useRef(null)

  useEffect(() => {
    fetchHealth()
    fetchClasses()
    fetchHistory()
    return () => stopCamera()
  }, [])

  async function fetchHealth() {
    try {
      const res = await fetch('/api/health')
      setHealth(await res.json())
    } catch {
      setHealth({ status: 'offline', weights: null })
    }
  }

  async function fetchClasses() {
    try {
      const res = await fetch('/api/classes')
      if (res.ok) {
        const data = await res.json()
        if (data.categories?.length) setCategories(data.categories)
      }
    } catch {
      // keep defaults
    }
  }

  async function fetchHistory() {
    try {
      const res = await fetch('/api/history?limit=100')
      if (res.ok) setHistory(await res.json())
    } catch {
      // backend offline
    }
  }

  async function clearHistory() {
    try {
      await fetch('/api/history', { method: 'DELETE' })
      fetchHistory()
    } catch {
      // ignore
    }
  }

  function handleFilesSelected(fileList) {
    const files = Array.from(fileList || [])
    if (!files.length) return
    setSelectedFiles(files)
    setError('')
    setResult(null)
    setBatchResults([])
    setPreviewUrl(URL.createObjectURL(files[0]))
  }

  function clearUpload() {
    setSelectedFiles([])
    setPreviewUrl('')
    setResult(null)
    setBatchResults([])
    setError('')
    if (fileInputRef.current) fileInputRef.current.value = ''
  }

  function clearCamera() {
    setLiveResult(null)
    setCameraError('')
  }

  async function runDetection() {
    if (!selectedFiles.length) return
    setLoading(true)
    setError('')
    try {
      if (selectedFiles.length === 1) {
        const formData = new FormData()
        formData.append('file', selectedFiles[0])
        const res = await fetch(`/api/detect?conf=${confidence}&source=upload`, { method: 'POST', body: formData })
        if (!res.ok) {
          const errData = await res.json().catch(() => ({}))
          throw new Error(errData.detail || `Server error (${res.status})`)
        }
        setResult(await res.json())
      } else {
        const formData = new FormData()
        for (const f of selectedFiles) formData.append('files', f)
        const res = await fetch(`/api/detect/batch?conf=${confidence}`, { method: 'POST', body: formData })
        if (!res.ok) {
          const errData = await res.json().catch(() => ({}))
          throw new Error(errData.detail || `Batch error (${res.status})`)
        }
        const data = await res.json()
        setBatchResults(data.results || [])
        if (data.results?.[0]) setResult(data.results[0])
      }
      fetchHistory()
    } catch (err) {
      setError(err.message || 'Failed to run waste detection.')
    } finally {
      setLoading(false)
    }
  }

  async function startCamera() {
    setCameraError('')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment', width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      })
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
        await videoRef.current.play()
      }
      setCameraActive(true)
      timerRef.current = setInterval(captureAndDetectFrame, 900)
    } catch (err) {
      setCameraError(err.message || 'Unable to access camera. Check browser permissions.')
    }
  }

  function stopCamera() {
    if (timerRef.current) {
      clearInterval(timerRef.current)
      timerRef.current = null
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop())
      streamRef.current = null
    }
    setCameraActive(false)
  }

  async function captureAndDetectFrame() {
    const video = videoRef.current
    const canvas = canvasRef.current
    if (!video || !canvas || video.readyState < 2) return
    canvas.width = video.videoWidth || 640
    canvas.height = video.videoHeight || 480
    canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height)

    canvas.toBlob(async (blob) => {
      if (!blob) return
      const formData = new FormData()
      formData.append('file', blob, 'frame.jpg')
      try {
        const res = await fetch(`/api/detect?conf=${confidence}&source=camera`, { method: 'POST', body: formData })
        if (res.ok) {
          const data = await res.json()
          setLiveResult(data)
          if (data.total_detections > 0) fetchHistory()
        }
      } catch {
        // ignore transient frame error
      }
    }, 'image/jpeg', 0.8)
  }

  const activeDetections = activeTab === 'camera' ? liveResult?.detections || [] : result?.detections || []
  const activeInferenceMs = activeTab === 'camera' ? liveResult?.inference_ms : result?.inference_ms
  const summary = history.summary || {}

  return (
    <div className="claude-shell dashboard-scope">
      <aside className="claude-sidebar">
        <div className="claude-sidebar-top">
          <div className="claude-brand">
            <img src="/logo.jpg" alt="EcoSort" className="brand-logo" />
            <span className="brand-title">EcoSort</span>
          </div>

          <nav className="claude-nav">
            <button
              type="button"
              className={`claude-nav-item ${activeTab === 'upload' ? 'active' : ''}`}
              onClick={() => {
                stopCamera()
                setActiveTab('upload')
              }}
            >
              <ImageIcon size={16} /> Image &amp; Batch
            </button>
            <button
              type="button"
              className={`claude-nav-item ${activeTab === 'camera' ? 'active' : ''}`}
              onClick={() => setActiveTab('camera')}
            >
              <Camera size={16} /> Live Camera
            </button>
            <button
              type="button"
              className={`claude-nav-item ${activeTab === 'audit' ? 'active' : ''}`}
              onClick={() => {
                stopCamera()
                fetchHistory()
                setActiveTab('audit')
              }}
            >
              <ClipboardList size={16} /> Audit Log
              {summary.total_items > 0 && <span className="claude-count">{summary.total_items}</span>}
            </button>
            <button
              type="button"
              className={`claude-nav-item ${activeTab === 'categories' ? 'active' : ''}`}
              onClick={() => {
                stopCamera()
                fetchHistory()
                setActiveTab('categories')
              }}
            >
              <BarChart3 size={16} /> Categories
            </button>
          </nav>
        </div>

        <div className="claude-sidebar-foot">
          {health.status === 'ok' && (
            <div className="claude-model-note">{health.weights || 'Model Ready'}</div>
          )}
          <div className="claude-user-row">
            <span className="claude-user-name">{user.name}</span>
            <button
              type="button"
              className="claude-icon-btn"
              title="Sign Out"
              onClick={() => {
                stopCamera()
                onLogout()
              }}
            >
              <LogOut size={15} />
            </button>
          </div>
        </div>
      </aside>

      <motion.main
        className="claude-main"
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ duration: 0.25 }}
      >
        <div className="claude-workspace">
          <header className="claude-header">
            <div>
              <h1>
                {activeTab === 'upload' && 'Waste Detection & Segregation'}
                {activeTab === 'camera' && 'Live Camera Stream'}
                {activeTab === 'audit' && 'Detection Audit Log'}
                {activeTab === 'categories' && 'Segregation Categories'}
              </h1>
              <p className="claude-sub">
                Sorted: {summary.total_items ?? 0} &nbsp;·&nbsp; Avg Latency: {summary.avg_inference_ms ?? 0} ms
              </p>
            </div>

            {(activeTab === 'upload' || activeTab === 'camera') && (
              <div className="slider-wrap">
                <label htmlFor="conf-slider">Threshold</label>
                <input
                  id="conf-slider"
                  type="range"
                  min="0.1"
                  max="0.9"
                  step="0.05"
                  value={confidence}
                  onChange={(e) => setConfidence(parseFloat(e.target.value))}
                />
                <span>{Math.round(confidence * 100)}%</span>
              </div>
            )}
          </header>

          {activeTab === 'upload' && (
            <div className="claude-flow">
              {error && <div className="alert alert-error">{error}</div>}

              {!selectedFiles.length ? (
                <div className="upload-empty-stage">
                  <div
                    className={`upload-drop-hero ${dragging ? 'dragging' : ''}`}
                    onClick={() => fileInputRef.current?.click()}
                    onDragOver={(e) => {
                      e.preventDefault()
                      setDragging(true)
                    }}
                    onDragLeave={() => setDragging(false)}
                    onDrop={(e) => {
                      e.preventDefault()
                      setDragging(false)
                      if (e.dataTransfer.files?.length) handleFilesSelected(e.dataTransfer.files)
                    }}
                  >
                    <Upload size={24} color="var(--text)" />
                    <h3>Drop waste image(s) to classify &amp; segregate</h3>
                    <p>Supports single photos or multi-image batches (JPG, PNG, WEBP)</p>
                    <button type="button" className="btn btn-primary" style={{ marginTop: 8 }}>
                      Browse Files
                    </button>
                  </div>
                </div>
              ) : (
                <div className="inspect-split">
                  <div className="inspect-left">
                    <div className="claude-preview" style={{ flex: 1, maxHeight: 'none' }}>
                      <img src={result?.annotated_image || previewUrl} alt="Waste detection result" />
                    </div>

                    <div className="inspect-toolbar">
                      <div style={{ display: 'flex', gap: 10 }}>
                        <button type="button" className="btn btn-ghost" onClick={() => fileInputRef.current?.click()}>
                          <Upload size={14} /> Change Image(s)
                        </button>
                        <button type="button" className="btn btn-ghost" onClick={clearUpload}>
                          <Trash2 size={14} /> Clear
                        </button>
                      </div>
                      <button
                        type="button"
                        className="btn btn-primary"
                        disabled={loading}
                        onClick={runDetection}
                      >
                        {loading ? <Loader2 size={15} /> : <CheckCircle2 size={15} />}
                        {loading ? 'Analyzing...' : selectedFiles.length > 1 ? `Detect Batch (${selectedFiles.length})` : 'Detect & Segregate'}
                      </button>
                    </div>

                    {batchResults.length > 1 && (
                      <div className="claude-batch-bar">
                        {batchResults.map((item, idx) => (
                          <button
                            key={idx}
                            type="button"
                            className={`btn ${result?.filename === item.filename ? 'btn-primary' : 'btn-ghost'}`}
                            onClick={() => setResult(item)}
                          >
                            {item.filename} ({item.total_detections})
                          </button>
                        ))}
                      </div>
                    )}
                  </div>

                  <div className="inspect-right">
                    <div className="claude-results-head" style={{ marginBottom: 12 }}>
                      <span>Segregation Output</span>
                      {activeInferenceMs !== undefined && <span>{activeInferenceMs} ms</span>}
                    </div>

                    {activeDetections.length === 0 ? (
                      <div className="inspect-placeholder">
                        <p>
                          {result
                            ? 'No waste items detected above the current threshold. Try lowering the threshold.'
                            : `${selectedFiles.length === 1 ? selectedFiles[0].name : `${selectedFiles.length} images`} ready. Click "Detect & Segregate" to run YOLO inference.`}
                        </p>
                      </div>
                    ) : (
                      <div className="claude-list" style={{ overflowY: 'auto' }}>
                        {activeDetections.map((det) => (
                          <div key={det.id} className="claude-list-row">
                            <div>
                              <div className="claude-row-title">
                                {det.category_display}
                                {det.raw_label.toLowerCase() !== det.category && (
                                  <span className="claude-row-raw"> ({det.raw_label})</span>
                                )}
                              </div>
                              <div className="claude-row-bin" style={{ fontSize: '0.82rem', marginTop: 2 }}>
                                → {det.bin_name}
                              </div>
                              <p className="claude-row-tip">{det.disposal_tip}</p>
                            </div>
                            <span className="claude-row-conf">{(det.confidence * 100).toFixed(1)}%</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              )}

              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                multiple
                hidden
                onChange={(e) => handleFilesSelected(e.target.files)}
              />
            </div>
          )}

          {activeTab === 'camera' && (
            <div className="claude-flow">
              {cameraError && <div className="alert alert-error">{cameraError}</div>}
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 14 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
                  {!cameraActive ? (
                    <button type="button" className="btn btn-primary" onClick={startCamera}>
                      <Camera size={15} /> Start Camera
                    </button>
                  ) : (
                    <button type="button" className="btn btn-danger" onClick={stopCamera}>
                      <Square size={15} /> Stop Camera
                    </button>
                  )}
                  <span className="claude-sub">
                    {cameraActive ? 'Streaming frames every ~0.9s' : 'Camera paused'}
                  </span>
                </div>
                <button type="button" className="btn btn-ghost" onClick={clearCamera}>
                  <Trash2 size={14} /> Clear
                </button>
              </div>

              <div className="claude-preview">
                <video ref={videoRef} muted playsInline style={{ display: liveResult?.annotated_image ? 'none' : 'block' }} />
                {liveResult?.annotated_image && <img src={liveResult.annotated_image} alt="Live detection feed" />}
                <canvas ref={canvasRef} hidden />
              </div>

              {activeDetections.length > 0 && (
                <section className="claude-results">
                  <div className="claude-results-head">
                    <span>Live Detections ({activeDetections.length})</span>
                    {activeInferenceMs !== undefined && <span>{activeInferenceMs} ms</span>}
                  </div>
                  <div className="claude-list">
                    {activeDetections.map((det) => (
                      <div key={det.id} className="claude-list-row">
                        <div>
                          <div className="claude-row-title">
                            {det.category_display}
                            <span className="claude-row-bin"> → {det.bin_name}</span>
                          </div>
                          <p className="claude-row-tip">{det.disposal_tip}</p>
                        </div>
                        <span className="claude-row-conf">{(det.confidence * 100).toFixed(1)}%</span>
                      </div>
                    ))}
                  </div>
                </section>
              )}
            </div>
          )}

          {activeTab === 'audit' && (
            <div className="claude-flow">
              <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 10 }}>
                <a className="btn btn-ghost" href="/api/export/csv" download>
                  <Download size={15} /> Export CSV
                </a>
                <button type="button" className="btn btn-danger" onClick={clearHistory}>
                  <Trash2 size={15} /> Clear Log
                </button>
              </div>

              {!history.items?.length ? (
                <p className="claude-sub">No detections logged yet.</p>
              ) : (
                <div className="table-wrap">
                  <table className="audit-table">
                    <thead>
                      <tr>
                        <th>ID</th>
                        <th>Timestamp</th>
                        <th>Source</th>
                        <th>Category</th>
                        <th>Assigned Bin</th>
                        <th>Confidence</th>
                        <th>Latency</th>
                      </tr>
                    </thead>
                    <tbody>
                      {history.items.map((row) => (
                        <tr key={row.id}>
                          <td>#{row.id}</td>
                          <td>{row.created_at?.slice(0, 19).replace('T', ' ')}</td>
                          <td>{row.source}</td>
                          <td style={{ fontWeight: 600, textTransform: 'capitalize' }}>{row.category}</td>
                          <td>{row.bin_name}</td>
                          <td>{(row.confidence * 100).toFixed(1)}%</td>
                          <td>{row.inference_ms} ms</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {activeTab === 'categories' && (
            <div className="claude-flow">
              <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
                <button type="button" className="btn btn-ghost" onClick={clearHistory}>
                  <Trash2 size={14} /> Clear Counts
                </button>
              </div>
              <div className="claude-results">
                <div className="claude-results-head">
                  <span>Cumulative Category Breakdown</span>
                </div>
                <div className="claude-list">
                  {categories.map((cat) => (
                    <div key={cat.key} className="claude-list-row">
                      <div>
                        <div className="claude-row-title">{cat.name}</div>
                        <p className="claude-row-tip">{cat.bin_name}</p>
                      </div>
                      <span className="claude-row-conf">{summary.by_category?.[cat.key] || 0}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      </motion.main>
    </div>
  )
}
