import { useState, useRef, useCallback } from 'react'
import axios from 'axios'

const API_URL = 'http://localhost:8000'

function App() {
  const [files, setFiles] = useState([])
  const [previews, setPreviews] = useState([])
  const [results, setResults] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [dragActive, setDragActive] = useState(false)
  const fileInputRef = useRef(null)

  const handleFiles = useCallback((selectedFiles) => {
    const validFiles = Array.from(selectedFiles).filter(file => {
      const ext = file.name.split('.').pop().toLowerCase()
      return ['jpg', 'jpeg', 'png'].includes(ext)
    })

    if (validFiles.length === 0) {
      setError('Please upload valid image files (JPG, JPEG, PNG)')
      return
    }

    setError(null)
    setFiles(validFiles)
    const previewUrls = validFiles.map(file => URL.createObjectURL(file))
    setPreviews(previewUrls)
    setResults([])
  }, [])

  const handleInputChange = (e) => {
    handleFiles(e.target.files)
  }

  const handleDrag = (e) => {
    e.preventDefault()
    e.stopPropagation()
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true)
    } else if (e.type === 'dragleave') {
      setDragActive(false)
    }
  }

  const handleDrop = (e) => {
    e.preventDefault()
    e.stopPropagation()
    setDragActive(false)
    handleFiles(e.dataTransfer.files)
  }

  const handleButtonClick = () => {
    fileInputRef.current?.click()
  }

  const analyzeImages = async () => {
    if (files.length === 0) return
    
    setLoading(true)
    setError(null)
    setResults([])

    try {
      const newResults = []
      
      for (const file of files) {
        const formData = new FormData()
        formData.append('file', file)
        
        const response = await axios.post(`${API_URL}/analyze`, formData, {
          headers: {
            'Content-Type': 'multipart/form-data'
          }
        })
        
        newResults.push(response.data)
      }
      
      setResults(newResults)
    } catch (err) {
      console.error('Analysis error:', err)
      setError(err.response?.data?.detail || 'Failed to analyze images. Please try again.')
    } finally {
      setLoading(false)
    }
  }

  const clearAll = () => {
    setFiles([])
    setPreviews([])
    setResults([])
    setError(null)
    if (fileInputRef.current) {
      fileInputRef.current.value = ''
    }
  }

  const downloadResult = (resultId) => {
    window.open(`${API_URL}/download/${resultId}`, '_blank')
  }

  return (
    <div className="app">
      {/* Header */}
      <header className="header">
        <h1>AI Image Detector</h1>
        <p>Detect AI-generated images and identify objects with deep learning</p>
      </header>

      <main className="main">
        {/* Upload Area */}
        <div 
          className={`upload-area ${dragActive ? 'drag-active' : ''}`}
          onDragEnter={handleDrag}
          onDragLeave={handleDrag}
          onDragOver={handleDrag}
          onDrop={handleDrop}
        >
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".jpg,.jpeg,.png"
            onChange={handleInputChange}
            className="file-input"
          />
          <div className="upload-content">
            <div className="upload-icon">📁</div>
            <p className="upload-text">
              <strong>Click to upload</strong> or drag and drop
            </p>
            <p className="upload-hint">JPG, JPEG, PNG up to 10MB</p>
            <button className="upload-btn" onClick={handleButtonClick}>
              Select Images
            </button>
          </div>
        </div>

        {/* Preview Section */}
        {previews.length > 0 && (
          <div className="preview-section">
            <h3>Selected Images ({previews.length})</h3>
            <div className="preview-grid">
              {previews.map((preview, index) => (
                <div key={index} className="preview-item">
                  <img src={preview} alt={`Preview ${index + 1}`} />
                  <span className="preview-name">{files[index]?.name}</span>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Action Buttons */}
        {files.length > 0 && (
          <div className="action-buttons">
            <button 
              className="analyze-btn" 
              onClick={analyzeImages}
              disabled={loading}
            >
              {loading ? 'Analyzing...' : 'Analyze Images'}
            </button>
            <button className="clear-btn" onClick={clearAll} disabled={loading}>
              Clear All
            </button>
          </div>
        )}

        {/* Loading */}
        {loading && (
          <div className="loading">
            <div className="spinner"></div>
            <p>Analyzing your images with AI...</p>
          </div>
        )}

        {/* Error */}
        {error && (
          <div className="error-message">
            ⚠️ {error}
          </div>
        )}

        {/* Results */}
        {results.length > 0 && (
          <div className="results-section">
            <h2>Analysis Results</h2>
            {results.map((result, index) => (
              <div key={result.id} className="result-card">
                <div className="result-header">
                  <h3>{result.filename}</h3>
                  <span className="processing-time">
                    ⚡ {result.processing_time_ms}ms
                  </span>
                </div>

                {/* AI vs Real Classification */}
                <div className="classification-result">
                  <h4>Image Classification</h4>
                  <div className={`classification-badge ${result.ai_vs_real.label === 'AI-Generated' ? 'ai' : 'real'}`}>
                    {result.ai_vs_real.label === 'AI-Generated' ? '🤖' : '📷'} 
                    {result.ai_vs_real.label}
                  </div>
                  <div className="confidence-bar">
                    <div 
                      className="confidence-fill"
                      style={{ width: `${result.ai_vs_real.confidence}%` }}
                    ></div>
                    <span className="confidence-text">
                      Confidence: {result.ai_vs_real.confidence}%
                    </span>
                  </div>
                  <div className="probabilities">
                    <div className="prob-item">
                      <span>AI-Generated:</span>
                      <strong>{result.ai_vs_real.all_probabilities['AI-Generated']}%</strong>
                    </div>
                    <div className="prob-item">
                      <span>Real Image:</span>
                      <strong>{result.ai_vs_real.all_probabilities['Real Image']}%</strong>
                    </div>
                  </div>
                </div>

                {/* Object Detection */}
                <div className="detection-result">
                  <h4>Detected Objects ({result.objects.length})</h4>
                  {result.objects.length === 0 ? (
                    <p className="no-objects">No objects detected</p>
                  ) : (
                    <div className="objects-list">
                      {result.objects.map((obj, idx) => (
                        <div key={idx} className="object-tag">
                          <span className="obj-label">{obj.label}</span>
                          <span className="obj-confidence">{obj.confidence}%</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                {/* Result Image */}
                {result.result_image_url && (
                  <div className="result-image-section">
                    <h4>Annotated Result</h4>
                    <img 
                      src={`${API_URL}${result.result_image_url}`} 
                      alt="Annotated result"
                      className="result-image"
                    />
                    <button 
                      className="download-btn"
                      onClick={() => downloadResult(result.id)}
                    >
                      ⬇️ Download Annotated Image
                    </button>
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </main>

      {/* Footer */}
      <footer className="footer">
        <p>Built with React + FastAPI + PyTorch + YOLOv8</p>
      </footer>
    </div>
  )
}

export default App

