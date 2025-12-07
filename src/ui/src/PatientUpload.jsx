"use client"

import { useState } from "react"
import axios from "axios"
import { CheckCircle, AlertCircle, Loader2, Upload, FileText, Sparkles, Brain, Shield, ChevronDown } from "lucide-react"
import "./Patient.css"

export default function PatientUpload() {
  const [mode, setMode] = useState("pdf")
  const [file, setFile] = useState(null)
  const [formData, setFormData] = useState({
    patient_id: "",
    Age: "",
    AMH: "",
    n_Follicles: "",
    E2_day5: "",
    AFC: "",
    Protocol: "" // Added Protocol field
  })
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [dragActive, setDragActive] = useState(false)

  // Protocol options
  const protocolOptions = [
    { value: "", label: "Select Protocol" },
    { value: "flexible antagonist", label: "Flexible Antagonist" },
    { value: "fixed antagonist", label: "Fixed Antagonist" },
    { value: "agonist", label: "Agonist" }
  ]

  const handleFileChange = (e) => {
    const selectedFile = e.target.files?.[0]
    if (selectedFile && selectedFile.type === "application/pdf") {
      setFile(selectedFile)
      setResult(null)
      setError(null)
    } else {
      setError("Please upload a valid PDF file")
    }
  }

  const handleDrag = (e) => {
    e.preventDefault()
    e.stopPropagation()
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true)
    } else if (e.type === "dragleave") {
      setDragActive(false)
    }
  }

  const handleDrop = (e) => {
    e.preventDefault()
    e.stopPropagation()
    setDragActive(false)
    const droppedFile = e.dataTransfer.files?.[0]
    if (droppedFile && droppedFile.type === "application/pdf") {
      setFile(droppedFile)
      setResult(null)
      setError(null)
    } else {
      setError("Please drop a valid PDF file")
    }
  }

  const handleFormChange = (e) => {
    const { name, value } = e.target
    setFormData(prev => ({
      ...prev,
      [name]: value
    }))
    setResult(null)
    setError(null)
  }

  const handleSubmit = async (e) => {
    e.preventDefault()
    setResult(null)
    setError(null)
    
    // Validation
    if (mode === "pdf" && !file) {
      setError("Please upload a PDF file")
      return
    }
    
    if (mode === "form") {
      const requiredFields = ["patient_id", "Age", "AMH", "n_Follicles", "E2_day5", "AFC", "Protocol"]
      const emptyFields = requiredFields.filter(field => !formData[field])
      if (emptyFields.length > 0) {
        const readableFields = emptyFields.map(field => 
          field === "Protocol" ? "Protocol" : field.replace(/_/g, " ")
        )
        setError(`Please fill in: ${readableFields.join(", ")}`)
        return
      }
    }

    try {
      setLoading(true)
      let response
      
      if (mode === "pdf") {
        const data = new FormData()
        data.append("pdf", file)
        response = await axios.post("http://127.0.0.1:8000/predict/", data, {
          headers: { "Content-Type": "multipart/form-data" },
        })
      } else {
        response = await axios.post("http://127.0.0.1:8000/predict_form/", formData, {
          headers: { "Content-Type": "application/json" },
        })
      }
      
      setResult(response.data)
    } catch (err) {
      setError(err.response?.data?.error || "Server error. Please try again.")
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="container">
      <div className="wrapper">
        {/* Header */}
        <div className="header">
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '0.5rem', marginBottom: '0.5rem' }}>
            <Brain size={32} className="iconSuccess" />
            <Sparkles size={24} className="iconSuccess" style={{ opacity: 0.8 }} />
          </div>
          <h1>IVF Response Predictor</h1>
          <p>Upload patient PDF or enter details manually to get AI-powered IVF treatment response predictions</p>
        </div>

        {/* Mode Selector */}
        <div className="modeSelector">
          <button
            className={`modeButton ${mode === "pdf" ? "active" : ""}`}
            onClick={() => setMode("pdf")}
            type="button"
          >
            <FileText className="icon" />
            <div style={{ textAlign: 'left' }}>
              <div style={{ fontWeight: '700' }}>PDF Upload</div>
              <div style={{ fontSize: '0.75rem', opacity: 0.8 }}>Extract data automatically</div>
            </div>
          </button>
          <button
            className={`modeButton ${mode === "form" ? "active" : ""}`}
            onClick={() => setMode("form")}
            type="button"
          >
            <Upload className="icon" />
            <div style={{ textAlign: 'left' }}>
              <div style={{ fontWeight: '700' }}>Manual Entry</div>
              <div style={{ fontSize: '0.75rem', opacity: 0.8 }}>Enter details manually</div>
            </div>
          </button>
        </div>

        {/* Form Card */}
        <div className="formCard">
          <form onSubmit={handleSubmit}>
            {mode === "pdf" && (
              <div>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1rem' }}>
                  <Shield size={20} className="iconSuccess" />
                  <label style={{ fontSize: '1rem', fontWeight: '600' }}>Upload Patient PDF Report</label>
                </div>
                <div
                  onDragEnter={handleDrag}
                  onDragLeave={handleDrag}
                  onDragOver={handleDrag}
                  onDrop={handleDrop}
                  className={`dragArea ${dragActive ? "active" : ""}`}
                  onClick={() => document.querySelector('input[type="file"]')?.click()}
                >
                  <Upload className="uploadIcon" />
                  {file ? (
                    <>
                      <p style={{ color: 'var(--primary)', fontWeight: '600' }}>✓ {file.name}</p>
                      <p>File ready for analysis</p>
                    </>
                  ) : (
                    <>
                      <p>Drag and drop your PDF file here</p>
                      <p>or click to select</p>
                    </>
                  )}
                  <input 
                    type="file" 
                    accept=".pdf" 
                    onChange={handleFileChange} 
                    style={{ display: "none" }} 
                    id="pdf-upload"
                  />
                  <button 
                    type="button" 
                    onClick={(e) => {
                      e.stopPropagation()
                      document.querySelector('input[type="file"]')?.click()
                    }}
                  >
                    {file ? 'Change File' : 'Browse Files'}
                  </button>
                </div>
              </div>
            )}

            {mode === "form" && (
              <div>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1.5rem' }}>
                  <Brain size={20} className="iconSuccess" />
                  <label style={{ fontSize: '1rem', fontWeight: '600' }}>Patient Information</label>
                </div>
                <div className="inputGrid">
                  {["patient_id", "Age", "AMH", "n_Follicles", "E2_day5", "AFC"].map((field) => (
                    <div key={field} className="inputGroup">
                      <label>
                        {field.replace(/_/g, " ")}
                        <span style={{ color: 'var(--error)' }}>*</span>
                      </label>
                      <input
                        type={field === "patient_id" ? "text" : "number"}
                        name={field}
                        value={formData[field]}
                        onChange={handleFormChange}
                        placeholder={`Enter ${field.replace(/_/g, " ").toLowerCase()}`}
                        required
                        min={field !== "patient_id" ? "0" : undefined}
                        step={field !== "patient_id" ? "0.01" : undefined}
                      />
                    </div>
                  ))}
                  
                  {/* Protocol Select Field */}
                  <div className="inputGroup" style={{ gridColumn: "span 2" }}>
                    <label>
                      Protocol
                      <span style={{ color: 'var(--error)' }}>*</span>
                    </label>
                    <div className="selectWrapper">
                      <select
                        name="Protocol"
                        value={formData.Protocol}
                        onChange={handleFormChange}
                        required
                        className="protocolSelect"
                      >
                        {protocolOptions.map((option) => (
                          <option key={option.value} value={option.value}>
                            {option.label}
                          </option>
                        ))}
                      </select>
                      <ChevronDown className="selectIcon" />
                    </div>
                  </div>
                </div>
              </div>
            )}

            <button type="submit" disabled={loading} className="submitButton">
              {loading ? (
                <>
                  <Loader2 className="iconSpin" />
                  Processing...
                </>
              ) : (
                <>
                  <Brain size={20} />
                  Generate AI Prediction
                </>
              )}
            </button>
          </form>
        </div>

        {/* Error State */}
        {error && (
          <div className="errorBox">
            <AlertCircle className="iconError" />
            <div>
              <p>Error Processing Request</p>
              <p>{error}</p>
            </div>
          </div>
        )}

        {/* Result State */}
        {result && (
          <div className="resultBox">
            <div className="resultHeader">
              <CheckCircle className="iconSuccess" />
              <h3>AI Prediction Results</h3>
            </div>
            <div className="resultContent">
              <div className="resultRow">
                <span>Patient ID:</span>
                <span>{result.patient_id}</span>
              </div>
              
              <div className="resultRow">
                <span>Predicted Response:</span>
                <span style={{ 
                  color: result.predicted_response?.toLowerCase().includes('good') ? 'var(--success)' : 'var(--warning)',
                  fontSize: '1.25rem'
                }}>
                  {result.predicted_response}
                </span>
              </div>
              
              {result.Protocol && (
                <div className="resultRow">
                  <span>Protocol:</span>
                  <span style={{ color: 'var(--primary)', fontSize: '1.125rem' }}>
                    {result.Protocol}
                  </span>
                </div>
              )}
              
              <div>
                <span style={{ display: 'block', marginBottom: '1rem', fontWeight: '600', color: 'var(--gray-700)' }}>
                  Probability Distribution:
                </span>
                <div className="probabilityGrid">
                  {Object.entries(result.probabilities || {}).map(([label, prob]) => (
                    <div key={label} className="probabilityItem">
                      <span>{label}:</span>
                      <span>{typeof prob === 'number' ? `${(prob * 100).toFixed(1)}%` : prob}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}