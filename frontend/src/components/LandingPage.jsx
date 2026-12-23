import { useState } from 'react'
import { motion } from 'framer-motion'
import { ArrowRight } from 'lucide-react'
import CapabilityVisual from './CapabilityVisual'

const NAV_ITEMS = [
  { id: 'capabilities', label: 'Capabilities', href: '#capabilities' },
  { id: 'segregation', label: 'Segregation', href: '#segregation' },
  { id: 'workspace', label: 'Workspace', href: '#workspace' },
]

const BENTO_CAPABILITIES = [
  {
    variant: 'detection',
    title: '6-Class Waste Detection',
    desc: 'Detects plastic, paper, cardboard, metal, glass, and organic waste in a single forward pass using YOLO deep learning.',
  },
  {
    variant: 'abstention',
    title: 'Open-Set Abstention',
    desc: 'Confidence-gated thresholding filters ambiguous items into a rest state instead of misrouting materials to the wrong bin.',
  },
  {
    variant: 'camera',
    title: 'Live Camera & Batch Stream',
    desc: 'Process single uploads, conveyor-style multi-image batches, or continuous live webcam frames with sub-second feedback.',
  },
  {
    variant: 'resilience',
    title: 'Camera Degradation Resilience',
    desc: 'Evaluated against motion blur, compression artifacts, white-balance drift, and low-light sensor noise.',
  },
  {
    variant: 'audit',
    title: 'Persistent SQLite Audit Log',
    desc: 'Every detected item, confidence score, and bin assignment is logged locally with one-click CSV compliance export.',
  },
  {
    variant: 'routing',
    title: 'Six-Stream Bin Routing',
    desc: 'Maps every detected waste item to its designated recycling or compost bin with clear handling guidance.',
  },
]

const SEGREGATION_BINS = [
  { name: 'Plastic', img: '/streams/plastic.jpg', bin: 'Stream 01 — Recyclable Polymers', note: 'PET bottles, rigid containers, and clean packaging.' },
  { name: 'Paper', img: '/streams/paper.jpg', bin: 'Stream 02 — Paper & Print', note: 'Office sheets, newspapers, and clean dry paper.' },
  { name: 'Cardboard', img: '/streams/cardboard.jpg', bin: 'Stream 03 — Corrugated', note: 'Flattened shipping cartons and fiberboard.' },
  { name: 'Metal', img: '/streams/metal.jpg', bin: 'Stream 04 — Ferrous & Aluminum', note: 'Beverage cans, tins, and scrap metal items.' },
  { name: 'Glass', img: '/streams/glass.jpg', bin: 'Stream 05 — Bottles & Jars', note: 'Clear, green, and amber glass containers.' },
  { name: 'Organic', img: '/streams/organic.jpg', bin: 'Stream 06 — Compostable', note: 'Food scraps, peels, and biodegradable waste.' },
]

export default function LandingPage({ onOpenAuth }) {
  const [hoveredNav, setHoveredNav] = useState(NAV_ITEMS[0].id)

  return (
    <div>
      <header className="navbar">
        <div className="nav-inner">
          <a href="#top" className="brand-link">
            <img src="/logo.jpg" alt="EcoSort Logo" className="brand-logo" />
            <span className="brand-title">EcoSort</span>
          </a>

          <nav className="nav-links" onMouseLeave={() => setHoveredNav(NAV_ITEMS[0].id)}>
            {NAV_ITEMS.map((item) => (
              <a
                key={item.id}
                href={item.href}
                className={`nav-link-item ${hoveredNav === item.id ? 'active' : ''}`}
                onMouseEnter={() => setHoveredNav(item.id)}
                onClick={() => setHoveredNav(item.id)}
              >
                {hoveredNav === item.id && (
                  <motion.span
                    layoutId="nav-pill"
                    className="nav-pill-bg"
                    transition={{ type: 'spring', stiffness: 380, damping: 30 }}
                  />
                )}
                {item.label}
              </a>
            ))}
          </nav>

          <div className="nav-actions">
            <button type="button" className="btn btn-ghost" onClick={() => onOpenAuth('login')}>
              Login
            </button>
            <button type="button" className="btn btn-primary" onClick={() => onOpenAuth('register')}>
              Register
            </button>
          </div>
        </div>
      </header>

      <div id="top" className="hero-wrapper">
        <img src="/hero-bg.jpg" alt="" className="hero-bg-image" />
        <img src="/hero-3d.jpg" alt="" className="hero-bg-3d" />
        <div className="hero-bg-scrim" />

        <div className="container">
          <section className="hero">
            <div className="hero-flank-grid">
              <div className="hero-side-col">
                <div className="hero-side-card">
                  <img src="/streams/plastic.jpg" alt="Plastic" className="hero-side-thumb" />
                  <div>
                    <div style={{ fontSize: '0.84rem', fontWeight: 600 }}>Plastic</div>
                    <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Stream 01</div>
                  </div>
                </div>
                <div className="hero-side-card">
                  <img src="/streams/paper.jpg" alt="Paper" className="hero-side-thumb" />
                  <div>
                    <div style={{ fontSize: '0.84rem', fontWeight: 600 }}>Paper</div>
                    <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Stream 02</div>
                  </div>
                </div>
                <div className="hero-side-card">
                  <img src="/streams/cardboard.jpg" alt="Cardboard" className="hero-side-thumb" />
                  <div>
                    <div style={{ fontSize: '0.84rem', fontWeight: 600 }}>Cardboard</div>
                    <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Stream 03</div>
                  </div>
                </div>
              </div>

              <motion.div
                className="hero-center-box"
                initial={{ opacity: 0, y: 16 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.4 }}
              >
                <div className="hero-eyebrow">Computer Vision Waste Segregation</div>
                <h1>Automated waste sorting built for real-world recycling.</h1>
                <p>
                  EcoSort identifies plastic, paper, cardboard, metal, glass, and organic materials from
                  images or live camera feeds, routing each item to the right bin with auditable metrics.
                </p>

                <div className="hero-cta">
                  <button
                    type="button"
                    className="btn btn-primary"
                    onClick={() => onOpenAuth('register')}
                  >
                    Access Platform <ArrowRight size={16} />
                  </button>
                  <button
                    type="button"
                    className="btn btn-ghost"
                    onClick={() => onOpenAuth('login')}
                  >
                    Sign In to Workspace
                  </button>
                </div>

                <div className="hero-metrics">
                  <div>
                    <div className="hero-metric-val">6 Streams</div>
                    <div className="hero-metric-label">Material categories</div>
                  </div>
                  <div>
                    <div className="hero-metric-val">2,527+</div>
                    <div className="hero-metric-label">Prepared dataset images</div>
                  </div>
                  <div>
                    <div className="hero-metric-val">Real-Time</div>
                    <div className="hero-metric-label">Batch &amp; webcam inference</div>
                  </div>
                </div>
              </motion.div>

              <div className="hero-side-col">
                <div className="hero-side-card">
                  <img src="/streams/metal.jpg" alt="Metal" className="hero-side-thumb" />
                  <div>
                    <div style={{ fontSize: '0.84rem', fontWeight: 600 }}>Metal</div>
                    <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Stream 04</div>
                  </div>
                </div>
                <div className="hero-side-card">
                  <img src="/streams/glass.jpg" alt="Glass" className="hero-side-thumb" />
                  <div>
                    <div style={{ fontSize: '0.84rem', fontWeight: 600 }}>Glass</div>
                    <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Stream 05</div>
                  </div>
                </div>
                <div className="hero-side-card">
                  <img src="/streams/organic.jpg" alt="Organic" className="hero-side-thumb" />
                  <div>
                    <div style={{ fontSize: '0.84rem', fontWeight: 600 }}>Organic</div>
                    <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Stream 06</div>
                  </div>
                </div>
              </div>
            </div>
          </section>
        </div>
      </div>

      <main className="container">
        <section id="capabilities" className="section">
          <div className="section-head">
            <h2>Core System Capabilities</h2>
            <p>
              Designed as a complete vision, segregation, and auditing workflow from dataset
              preparation to live inference.
            </p>
          </div>

          <div className="bento-grid">
            {BENTO_CAPABILITIES.map((item, index) => (
              <motion.div
                key={item.title}
                className="stream-card"
                initial={{ opacity: 0, y: 12 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true, amount: 0.2 }}
                transition={{ duration: 0.3, delay: index * 0.04 }}
              >
                <CapabilityVisual variant={item.variant} />
                <div className="stream-card-body">
                  <h3>{item.title}</h3>
                  <p>{item.desc}</p>
                </div>
              </motion.div>
            ))}
          </div>
        </section>

        <section id="segregation" className="section">
          <div className="section-head">
            <h2>Six-Stream Segregation Architecture</h2>
            <p>
              Every detected item is mapped deterministically to its target recycling or compost
              stream with clear handling guidance.
            </p>
          </div>

          <div className="bento-grid">
            {SEGREGATION_BINS.map((bin) => (
              <div key={bin.name} className="stream-card">
                <img src={bin.img} alt={bin.name} className="stream-card-img" />
                <div className="stream-card-body">
                  <div style={{ fontSize: '0.82rem', fontWeight: 600, color: 'var(--text-muted)' }}>
                    {bin.bin}
                  </div>
                  <h3>{bin.name}</h3>
                  <p>{bin.note}</p>
                </div>
              </div>
            ))}
          </div>
        </section>

        <section id="workspace" className="section">
          <div
            className="paper-card"
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: '24px',
            }}
          >
            <div style={{ maxWidth: 680 }}>
              <h2 style={{ fontSize: '1.75rem', marginBottom: 8 }}>
                Ready to inspect waste streams in real time?
              </h2>
              <p style={{ color: 'var(--text-muted)', fontSize: '0.95rem' }}>
                Sign in or create an operator account to access image &amp; batch detection, live
                camera sorting, and SQLite audit logs.
              </p>
            </div>
            <div style={{ display: 'flex', gap: 12 }}>
              <button type="button" className="btn btn-ghost" onClick={() => onOpenAuth('login')}>
                Login
              </button>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => onOpenAuth('register')}
              >
                Create Account <ArrowRight size={16} />
              </button>
            </div>
          </div>
        </section>
      </main>
    </div>
  )
}
