import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App'
import './index.css'

class RootErrorBoundary extends React.Component<
  { children: React.ReactNode },
  { error: string | null }
> {
  constructor(props: { children: React.ReactNode }) {
    super(props)
    this.state = { error: null }
  }
  static getDerivedStateFromError(error: unknown) {
    return { error: error instanceof Error ? error.message : String(error) }
  }
  componentDidCatch(error: unknown, info: React.ErrorInfo) {
    console.error('Regnox crashed', error, info)
  }
  render() {
    if (this.state.error) {
      return (
        <div role="alert" className="min-h-screen bg-canvas p-8 text-foreground">
          <div className="mx-auto max-w-xl rounded-xl border border-rose-400/30 bg-rose-400/10 p-5">
            <h1 className="text-lg font-semibold">Regnox failed to render</h1>
            <p className="mt-2 font-mono text-sm text-rose-200">{this.state.error}</p>
            <button
              type="button"
              className="mt-4 rounded-lg border border-rose-300/30 px-4 py-2 text-sm font-medium hover:bg-rose-400/10"
              onClick={() => window.location.reload()}
            >
              Reload app
            </button>
          </div>
        </div>
      )
    }
    return this.props.children
  }
}

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <RootErrorBoundary>
      <App />
    </RootErrorBoundary>
  </React.StrictMode>,
)
