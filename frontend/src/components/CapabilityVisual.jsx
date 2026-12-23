export default function CapabilityVisual({ variant }) {
  if (variant === 'detection') {
    return (
      <div className="cap-vis">
        <img src="/streams/plastic.jpg" alt="YOLO Waste Detection" className="cap-vis-bg" />
        <div className="cap-bbox" style={{ top: '20%', left: '16%', width: '34%', height: '62%' }}>
          <span className="cap-bbox-tag">Plastic</span>
        </div>
        <div className="cap-bbox" style={{ top: '28%', left: '56%', width: '28%', height: '52%' }}>
          <span className="cap-bbox-tag">Metal</span>
        </div>
      </div>
    )
  }

  if (variant === 'abstention') {
    return (
      <div className="cap-vis cap-vis-pad">
        <div className="cap-row cap-row-pass">
          <span>PET Bottle</span>
          <span>Accepted → Stream 01</span>
        </div>
        <div className="cap-threshold-line">
          <span>Confidence Gate</span>
        </div>
        <div className="cap-row cap-row-reject">
          <span>Ambiguous Object</span>
          <span>Rest (Abstained)</span>
        </div>
      </div>
    )
  }

  if (variant === 'camera') {
    return (
      <div className="cap-vis cap-vis-grid">
        <div className="cap-frame">
          <img src="/streams/cardboard.jpg" alt="Frame 1" />
          <span className="cap-frame-label">CAM-01</span>
        </div>
        <div className="cap-frame">
          <img src="/streams/metal.jpg" alt="Frame 2" />
          <span className="cap-frame-label">BATCH 2/3</span>
        </div>
        <div className="cap-frame">
          <img src="/streams/glass.jpg" alt="Frame 3" />
          <span className="cap-frame-label">BATCH 3/3</span>
        </div>
      </div>
    )
  }

  if (variant === 'resilience') {
    return (
      <div className="cap-vis cap-vis-split">
        <div className="cap-split-half">
          <img src="/streams/paper.jpg" alt="Clean Input" />
          <span className="cap-frame-label">Clean Input</span>
        </div>
        <div className="cap-split-half">
          <img
            src="/streams/paper.jpg"
            alt="Degraded Sensor Input"
            style={{ filter: 'grayscale(100%) blur(1.6px) contrast(1.35) brightness(0.7)' }}
          />
          <span className="cap-frame-label">Blur + Noise</span>
        </div>
      </div>
    )
  }

  if (variant === 'audit') {
    return (
      <div className="cap-vis cap-vis-pad">
        <div className="cap-table-row cap-table-head">
          <span>ID</span>
          <span>Category</span>
          <span>Stream</span>
          <span>Source</span>
        </div>
        <div className="cap-table-row">
          <span>#104</span>
          <span>Plastic</span>
          <span>Stream 01</span>
          <span>Upload</span>
        </div>
        <div className="cap-table-row">
          <span>#103</span>
          <span>Metal</span>
          <span>Stream 04</span>
          <span>Camera</span>
        </div>
        <div className="cap-table-row">
          <span>#102</span>
          <span>Cardboard</span>
          <span>Stream 03</span>
          <span>Batch</span>
        </div>
      </div>
    )
  }

  return (
    <div className="cap-vis cap-vis-pad">
      <div className="cap-row cap-row-pass">
        <span>Plastic / Glass / Metal</span>
        <span>Recycling Streams</span>
      </div>
      <div className="cap-row cap-row-pass">
        <span>Paper / Cardboard</span>
        <span>Fiber Streams</span>
      </div>
      <div className="cap-row cap-row-reject">
        <span>Organic Waste</span>
        <span>Compost Stream</span>
      </div>
    </div>
  )
}
