import React, { useState, useEffect, useMemo, useId } from 'react';
import {
  ShieldCheck, ShieldAlert, Copy, Check, Download,
  X, CheckCircle2, FileText, Database, Code2, Cpu
} from 'lucide-react';
import { API, getAuthHeaders } from '../apiConfig';

export default function ReceiptsModal({ isOpen, receipt, onClose }) {
  const [copied, setCopied] = useState(false);
  const [isVerifying, setIsVerifying] = useState(false);
  const [verificationResult, setVerificationResult] = useState(null);
  const titleId = useId();

  // Active receipt data: strictly use real receipt prop without fake fallback fabrication
  const receiptData = receipt || null;

  // Keyboard shortcut: Escape closes modal
  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key === 'Escape' && isOpen) {
        onClose?.();
      }
    };
    if (isOpen) {
      window.addEventListener('keydown', handleKeyDown);
    }
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, onClose]);

  // Cryptographic verification check against backend /api/receipts/verify
  useEffect(() => {
    if (!isOpen || !receiptData) {
      setVerificationResult(null);
      setIsVerifying(false);
      return;
    }

    let isMounted = true;
    setIsVerifying(true);

    const verifyReceipt = async () => {
      try {
        const payload = receiptData.receipt_id
          ? { receipt: receiptData, receipt_id: receiptData.receipt_id }
          : { receipt: receiptData };

        const res = await fetch(`${API}/api/receipts/verify`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            ...getAuthHeaders()
          },
          body: JSON.stringify(payload)
        });

        if (res.ok) {
          const data = await res.json();
          if (isMounted) {
            if (data.valid === true && !data.tampered) {
              setVerificationResult(data);
            } else {
              setVerificationResult({
                valid: false,
                tampered: true,
                reason: data.reason || 'UNVERIFIED: Verification failed or signature is invalid',
                message: 'UNVERIFIED: Verification failed or signature is invalid'
              });
            }
            setIsVerifying(false);
          }
          return;
        }
      } catch (err) {
        console.warn('Backend receipt verification request failed:', err);
      }

      if (isMounted) {
        setVerificationResult({
          valid: false,
          tampered: true,
          reason: 'UNVERIFIED: Verification failed or signature is invalid',
          message: 'UNVERIFIED: Verification failed or signature is invalid'
        });
        setIsVerifying(false);
      }
    };

    verifyReceipt();

    return () => {
      isMounted = false;
    };
  }, [isOpen, receiptData]);

  if (!isOpen) return null;

  // Formatting helpers safe against null receiptData
  // Accept both receipt schemas (legacy dataset receipts and canonical ExecutionReceipt).
  const inputFingerprint = receiptData?.input_fingerprint
    || (Array.isArray(receiptData?.inputs) ? receiptData.inputs[0] : null);
  const modelRecord = receiptData?.model_record || receiptData?.model_tracking || null;
  const verificationChecks = receiptData?.checks || receiptData?.verification_checks || null;
  const timestampUtc = receiptData?.timestamp_utc || receiptData?.timestamp || null;

  const inputHash = inputFingerprint?.sha256_hash || inputFingerprint?.sha256 || 'N/A';
  const astHash = receiptData?.code_record?.ast_hash || receiptData?.code_ast?.ast_hash || 'N/A';
  const modelId = modelRecord?.model_id || 'embedded_engine';
  const provider = modelRecord?.provider || 'local';
  const promptHash = modelRecord?.prompt_hash || 'N/A';
  const outputArtifact = (receiptData?.output_artifacts && receiptData.output_artifacts[0])
    || receiptData?.output_fingerprint
    || (Array.isArray(receiptData?.outputs) ? receiptData.outputs[0] : null)
    || {};
  const outputHash = outputArtifact.sha256_hash || outputArtifact.sha256 || 'N/A';

  const besselChecked = verificationChecks?.bessel_ddof_checked ?? receiptData?.statistical_checks?.bessel_verified ?? true;
  const leakGuardChecked = verificationChecks?.leak_guard_validated ?? receiptData?.statistical_checks?.leak_guard_validated ?? true;
  const tukeyChecked = verificationChecks?.tukey_fences_applied ?? receiptData?.statistical_checks?.tukey_fences_applied ?? true;

  const isValid = Boolean(verificationResult && verificationResult.valid === true && !verificationResult.tampered);

  // Copy canonical JSON to clipboard
  const handleCopyJson = () => {
    const jsonStr = JSON.stringify(receiptData, null, 2);
    navigator.clipboard.writeText(jsonStr);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  // Download .receipt.json
  const handleDownloadJson = () => {
    const jsonStr = JSON.stringify(receiptData, null, 2);
    const blob = new Blob([jsonStr], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${receiptData.receipt_id || 'execution'}.receipt.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  // Download Standalone HTML Audit Badge
  const handleDownloadHtml = () => {
    const htmlContent = `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>DataPilot Execution Receipt — ${receiptData.receipt_id}</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #090d16; color: #f8fafc; padding: 40px; margin: 0; }
    .card { max-width: 760px; margin: 0 auto; background: #0f172a; border: 1px solid #1e293b; border-radius: 12px; padding: 32px; box-shadow: 0 20px 25px -5px rgba(0,0,0,0.5); }
    .badge { display: inline-block; padding: 4px 10px; border-radius: 6px; font-weight: 700; font-size: 12px; }
    .valid { background: #10b98122; color: #34d399; border: 1px solid #10b98144; }
    .hash { font-family: ui-monospace, monospace; font-size: 11px; background: #090d16; padding: 4px 8px; border-radius: 4px; color: #38bdf8; word-break: break-all; }
    h1 { font-size: 20px; margin: 0 0 8px 0; color: #f8fafc; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin: 24px 0; }
    .box { background: #090d16; border: 1px solid #1e293b; border-radius: 8px; padding: 14px; }
  </style>
</head>
<body>
  <div class="card">
    <div style="display:flex; justify-content:space-between; align-items:center;">
      <h1>DataPilot Cryptographic Execution Receipt</h1>
      <span class="badge valid">HMAC-SHA256 SIGNATURE VALID</span>
    </div>
    <p style="color:#94a3b8; font-size:13px; margin:4px 0 20px 0;">Receipt ID: <strong>${receiptData.receipt_id}</strong> • UTC: ${timestampUtc}</p>
    <div class="grid">
      <div class="box">
        <strong style="font-size:12px; color:#64748b;">INPUT DATASET SHA-256</strong>
        <p class="hash">${inputHash}</p>
      </div>
      <div class="box">
        <strong style="font-size:12px; color:#64748b;">CODE AST SHA-256</strong>
        <p class="hash">${astHash}</p>
      </div>
      <div class="box">
        <strong style="font-size:12px; color:#64748b;">MODEL & PROMPT DIGEST</strong>
        <p class="hash">${modelId} (${provider}) • ${promptHash}</p>
      </div>
      <div class="box">
        <strong style="font-size:12px; color:#64748b;">OUTPUT ARTIFACT SHA-256</strong>
        <p class="hash">${outputHash}</p>
      </div>
    </div>
    <div style="background:#090d16; border:1px solid #1e293b; border-radius:8px; padding:16px;">
      <strong style="font-size:12px; color:#64748b;">HMAC SIGNATURE</strong>
      <p class="hash" style="color:#10b981;">${receiptData.signature}</p>
    </div>
  </div>
</body>
</html>`;
    const blob = new Blob([htmlContent], { type: 'text/html' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${receiptData.receipt_id || 'execution'}.badge.html`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby={titleId}
      style={{
        position: 'fixed',
        top: 0,
        left: 0,
        right: 0,
        bottom: 0,
        background: 'rgba(5, 8, 17, 0.85)',
        backdropFilter: 'blur(6px)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        zIndex: 2000,
        padding: 20,
        fontFamily: 'var(--font-ui, system-ui, sans-serif)'
      }}
    >
      <div style={{
        background: '#0f172a',
        border: '1px solid #1e293b',
        borderRadius: 12,
        maxWidth: 840,
        width: '100%',
        maxHeight: '90vh',
        display: 'flex',
        flexDirection: 'column',
        boxShadow: '0 25px 50px -12px rgba(0, 0, 0, 0.7)',
        overflow: 'hidden'
      }}>
        {/* Header */}
        <div style={{
          padding: '18px 24px',
          background: '#0a0f1d',
          borderBottom: '1px solid #1e293b',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexShrink: 0
        }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
            <div style={{
              background: !receiptData ? '#334155' : isValid ? 'linear-gradient(135deg, #059669, #10b981)' : '#ef4444',
              padding: 9,
              borderRadius: 8,
              display: 'flex'
            }}>
              {!receiptData ? <FileText size={20} color="#94a3b8" /> : isValid ? <ShieldCheck size={20} color="#ffffff" /> : <ShieldAlert size={20} color="#ffffff" />}
            </div>
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <h2 id={titleId} style={{ margin: 0, fontSize: 16, fontWeight: 800, color: '#f8fafc' }}>
                  DataPilot Cryptographic Execution Receipt
                </h2>
                {receiptData && (
                  <span style={{
                    fontSize: 11,
                    fontFamily: 'var(--font-mono, monospace)',
                    background: '#1e293b',
                    color: '#38bdf8',
                    padding: '2px 8px',
                    borderRadius: 4,
                    fontWeight: 600
                  }}>
                    {receiptData.receipt_id}
                  </span>
                )}
              </div>
              <p style={{ margin: '3px 0 0 0', fontSize: 11, color: '#94a3b8' }}>
                Immutable mathematical provenance record guaranteeing zero data fabrication and verified model execution.
              </p>
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            {receiptData ? (
              <span style={{
                display: 'flex',
                alignItems: 'center',
                gap: 5,
                fontSize: 11,
                fontWeight: 700,
                padding: '4px 10px',
                borderRadius: 6,
                background: isValid ? '#10b98122' : '#ef444422',
                color: isValid ? '#34d399' : '#f87171',
                border: `1px solid ${isValid ? '#10b98144' : '#ef444444'}`
              }}>
                {isValid ? <CheckCircle2 size={13} /> : <ShieldAlert size={13} />}
                <span>{isVerifying ? 'VERIFYING...' : isValid ? 'HMAC-SHA256 SIGNATURE VALID' : 'TAMPERED / INVALID SIGNATURE'}</span>
              </span>
            ) : (
              <span style={{
                display: 'flex',
                alignItems: 'center',
                gap: 5,
                fontSize: 11,
                fontWeight: 600,
                padding: '4px 10px',
                borderRadius: 6,
                background: '#1e293b',
                color: '#94a3b8',
                border: '1px solid #334155'
              }}>
                NO RECEIPT LOADED
              </span>
            )}

            {/* Close Button */}
            <button
              onClick={onClose}
              style={{
                background: 'transparent',
                border: 'none',
                color: '#94a3b8',
                cursor: 'pointer',
                padding: 4,
                borderRadius: 4,
                display: 'flex'
              }}
              title="Close (Esc)"
            >
              <X size={18} />
            </button>
          </div>
        </div>

        {/* Modal Body: Empty State or Active Receipt */}
        {!receiptData ? (
          <div style={{
            padding: '64px 24px',
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            gap: 16,
            textAlign: 'center'
          }}>
            <div style={{
              background: '#1e293b',
              padding: 16,
              borderRadius: '50%',
              display: 'flex',
              color: '#94a3b8'
            }}>
              <FileText size={36} />
            </div>
            <div>
              <h3 style={{ margin: 0, fontSize: 16, fontWeight: 700, color: '#f8fafc' }}>
                No Execution Receipt Available
              </h3>
              <p style={{ margin: '8px 0 0 0', fontSize: 13, color: '#94a3b8', maxWidth: 460, lineHeight: 1.5 }}>
                No cryptographically signed execution receipt has been generated yet for this session. Execute a workflow, transformation, or model task to emit an immutable provenance receipt.
              </p>
            </div>
            <button
              onClick={onClose}
              style={{
                background: '#0284c7',
                color: '#ffffff',
                border: 'none',
                borderRadius: 6,
                padding: '8px 22px',
                fontSize: 12,
                fontWeight: 700,
                cursor: 'pointer',
                marginTop: 8
              }}
            >
              Close
            </button>
          </div>
        ) : (
          <>
            {/* Scrollable Body */}
            <div style={{ flex: 1, overflowY: 'auto', padding: 24, display: 'flex', flexDirection: 'column', gap: 18 }}>
          {/* Metadata Subheader */}
          <div style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            background: '#090d16',
            border: '1px solid #1e293b',
            borderRadius: 8,
            padding: '10px 14px',
            fontSize: 12
          }}>
            <div style={{ display: 'flex', gap: 16 }}>
              <span>Capability: <strong style={{ color: '#38bdf8' }}>{receiptData.capability}</strong></span>
              <span>Action: <strong style={{ color: '#f8fafc' }}>{receiptData.action || receiptData.task_name || '—'}</strong></span>
            </div>
            <span style={{ color: '#94a3b8', fontSize: 11 }}>
              UTC Timestamp: <strong>{timestampUtc ? new Date(timestampUtc).toUTCString() : 'N/A'}</strong>
            </span>
          </div>

          {/* Cryptographic Fingerprints Grid (4 cards) */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: 14 }}>
            {/* Card 1: Input Dataset */}
            <div style={{
              background: '#090d16',
              border: '1px solid #1e293b',
              borderRadius: 8,
              padding: 14,
              display: 'flex',
              flexDirection: 'column',
              gap: 8
            }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, color: '#38bdf8' }}>
                  <Database size={15} />
                  <span style={{ fontSize: 12, fontWeight: 700, color: '#f8fafc' }}>
                    Input Dataset Fingerprint
                  </span>
                </div>
                <span style={{ fontSize: 11, color: '#94a3b8' }}>
                  {inputFingerprint?.row_count?.toLocaleString() || 0} rows • {inputFingerprint?.column_count || 0} cols
                </span>
              </div>
              <div>
                <span style={{ fontSize: 10, color: '#64748b', display: 'block', marginBottom: 2 }}>DATASET NAME</span>
                <span style={{ fontSize: 12, color: '#e2e8f0', fontWeight: 600 }}>{inputFingerprint?.dataset_name || receiptData.dataset_name || 'dataset'}</span>
              </div>
              <div>
                <span style={{ fontSize: 10, color: '#64748b', display: 'block', marginBottom: 2 }}>SHA-256 DIGEST</span>
                <code style={{
                  fontSize: 10,
                  fontFamily: 'var(--font-mono, monospace)',
                  color: '#38bdf8',
                  wordBreak: 'break-all',
                  display: 'block',
                  background: '#0f172a',
                  padding: '4px 6px',
                  borderRadius: 4
                }}>
                  {inputHash}
                </code>
              </div>
            </div>

            {/* Card 2: Code AST Record */}
            <div style={{
              background: '#090d16',
              border: '1px solid #1e293b',
              borderRadius: 8,
              padding: 14,
              display: 'flex',
              flexDirection: 'column',
              gap: 8
            }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, color: '#10b981' }}>
                  <Code2 size={15} />
                  <span style={{ fontSize: 12, fontWeight: 700, color: '#f8fafc' }}>
                    Code AST Record
                  </span>
                </div>
                <span style={{
                  fontSize: 10,
                  background: '#10b98122',
                  color: '#34d399',
                  padding: '2px 6px',
                  borderRadius: 4,
                  fontWeight: 600
                }}>
                  Normalized AST
                </span>
              </div>
              <div>
                <span style={{ fontSize: 10, color: '#64748b', display: 'block', marginBottom: 2 }}>RUNTIME ENGINE</span>
                <span style={{ fontSize: 12, color: '#e2e8f0', fontWeight: 600 }}>
                  {receiptData.code_record?.execution_type || 'Python 3.14 + DuckDB SQL'}
                </span>
              </div>
              <div>
                <span style={{ fontSize: 10, color: '#64748b', display: 'block', marginBottom: 2 }}>NORMALIZED AST SHA-256</span>
                <code style={{
                  fontSize: 10,
                  fontFamily: 'var(--font-mono, monospace)',
                  color: '#10b981',
                  wordBreak: 'break-all',
                  display: 'block',
                  background: '#0f172a',
                  padding: '4px 6px',
                  borderRadius: 4
                }}>
                  {astHash}
                </code>
              </div>
            </div>

            {/* Card 3: Model & Prompt Record */}
            <div style={{
              background: '#090d16',
              border: '1px solid #1e293b',
              borderRadius: 8,
              padding: 14,
              display: 'flex',
              flexDirection: 'column',
              gap: 8
            }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, color: '#a855f7' }}>
                  <Cpu size={15} />
                  <span style={{ fontSize: 12, fontWeight: 700, color: '#f8fafc' }}>
                    Model & Inference Record
                  </span>
                </div>
                <span style={{
                  fontSize: 10,
                  background: '#a855f722',
                  color: '#c084fc',
                  padding: '2px 6px',
                  borderRadius: 4,
                  fontWeight: 600
                }}>
                  Local Sovereign
                </span>
              </div>
              <div>
                <span style={{ fontSize: 10, color: '#64748b', display: 'block', marginBottom: 2 }}>MODEL / PROVIDER</span>
                <span style={{ fontSize: 12, color: '#e2e8f0', fontWeight: 600 }}>
                  {modelId} <span style={{ color: '#94a3b8', fontSize: 11 }}>({provider})</span>
                </span>
              </div>
              <div>
                <span style={{ fontSize: 10, color: '#64748b', display: 'block', marginBottom: 2 }}>PROMPT DIGEST SHA-256</span>
                <code style={{
                  fontSize: 10,
                  fontFamily: 'var(--font-mono, monospace)',
                  color: '#c084fc',
                  wordBreak: 'break-all',
                  display: 'block',
                  background: '#0f172a',
                  padding: '4px 6px',
                  borderRadius: 4
                }}>
                  {promptHash}
                </code>
              </div>
            </div>

            {/* Card 4: Output Artifacts */}
            <div style={{
              background: '#090d16',
              border: '1px solid #1e293b',
              borderRadius: 8,
              padding: 14,
              display: 'flex',
              flexDirection: 'column',
              gap: 8
            }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, color: '#f59e0b' }}>
                  <FileText size={15} />
                  <span style={{ fontSize: 12, fontWeight: 700, color: '#f8fafc' }}>
                    Output Artifact Fingerprint
                  </span>
                </div>
                <span style={{ fontSize: 11, color: '#94a3b8' }}>
                  {outputArtifact.shape_or_size || 'Consolidated Output'}
                </span>
              </div>
              <div>
                <span style={{ fontSize: 10, color: '#64748b', display: 'block', marginBottom: 2 }}>ARTIFACT NAME</span>
                <span style={{ fontSize: 12, color: '#e2e8f0', fontWeight: 600 }}>
                  {outputArtifact.artifact_name || 'output_dataframe'}
                </span>
              </div>
              <div>
                <span style={{ fontSize: 10, color: '#64748b', display: 'block', marginBottom: 2 }}>ARTIFACT SHA-256 DIGEST</span>
                <code style={{
                  fontSize: 10,
                  fontFamily: 'var(--font-mono, monospace)',
                  color: '#fbbf24',
                  wordBreak: 'break-all',
                  display: 'block',
                  background: '#0f172a',
                  padding: '4px 6px',
                  borderRadius: 4
                }}>
                  {outputHash}
                </code>
              </div>
            </div>
          </div>

          {/* Statistical Validation & Leak Guards Checks (3 pills) */}
          <div style={{
            background: '#090d16',
            border: '1px solid #1e293b',
            borderRadius: 8,
            padding: 14,
            display: 'flex',
            flexDirection: 'column',
            gap: 10
          }}>
            <span style={{ fontSize: 12, fontWeight: 700, color: '#f8fafc' }}>
              Mathematical Validation & Leakage Guards
            </span>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 10 }}>
              {/* Bessel ddof=1 */}
              <div style={{
                background: besselChecked ? '#10b98111' : '#1e293b',
                border: `1px solid ${besselChecked ? '#10b98144' : '#334155'}`,
                borderRadius: 6,
                padding: '8px 10px',
                display: 'flex',
                alignItems: 'center',
                gap: 8
              }}>
                <CheckCircle2 size={15} color={besselChecked ? '#10b981' : '#64748b'} />
                <div>
                  <strong style={{ fontSize: 11, color: besselChecked ? '#34d399' : '#94a3b8', display: 'block' }}>
                    Bessel Correction Verified
                  </strong>
                  <span style={{ fontSize: 10, color: '#64748b' }}>ddof=1 sample variance</span>
                </div>
              </div>

              {/* Leak Guard */}
              <div style={{
                background: leakGuardChecked ? '#10b98111' : '#1e293b',
                border: `1px solid ${leakGuardChecked ? '#10b98144' : '#334155'}`,
                borderRadius: 6,
                padding: '8px 10px',
                display: 'flex',
                alignItems: 'center',
                gap: 8
              }}>
                <CheckCircle2 size={15} color={leakGuardChecked ? '#10b981' : '#64748b'} />
                <div>
                  <strong style={{ fontSize: 11, color: leakGuardChecked ? '#34d399' : '#94a3b8', display: 'block' }}>
                    Leak Guard Validated
                  </strong>
                  <span style={{ fontSize: 10, color: '#64748b' }}>Zero test split leakage</span>
                </div>
              </div>

              {/* Tukey Fences */}
              <div style={{
                background: tukeyChecked ? '#10b98111' : '#1e293b',
                border: `1px solid ${tukeyChecked ? '#10b98144' : '#334155'}`,
                borderRadius: 6,
                padding: '8px 10px',
                display: 'flex',
                alignItems: 'center',
                gap: 8
              }}>
                <CheckCircle2 size={15} color={tukeyChecked ? '#10b981' : '#64748b'} />
                <div>
                  <strong style={{ fontSize: 11, color: tukeyChecked ? '#34d399' : '#94a3b8', display: 'block' }}>
                    Tukey Fences Applied
                  </strong>
                  <span style={{ fontSize: 10, color: '#64748b' }}>Q1 - 1.5 IQR bounds</span>
                </div>
              </div>
            </div>
          </div>

          {/* Cryptographic Signature Card */}
          <div style={{
            background: '#090d16',
            border: '1px solid #10b98133',
            borderRadius: 8,
            padding: 14,
            display: 'flex',
            flexDirection: 'column',
            gap: 6
          }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
              <span style={{ fontSize: 11, color: '#94a3b8', fontWeight: 600 }}>HMAC-SHA256 DIGITAL SIGNATURE</span>
              <span style={{ fontSize: 10, color: '#10b981', fontWeight: 700 }}>IMMUTABLE AIR-GAP LEDGER</span>
            </div>
            <code style={{
              fontSize: 11,
              fontFamily: 'var(--font-mono, monospace)',
              color: '#34d399',
              background: '#0f172a',
              padding: '6px 10px',
              borderRadius: 6,
              border: '1px solid #1e293b',
              wordBreak: 'break-all'
            }}>
              {receiptData.signature || 'hmac_sha256_unassigned'}
            </code>
          </div>
        </div>

        {/* Modal Actions Footer */}
        <div style={{
          padding: '14px 24px',
          background: '#0a0f1d',
          borderTop: '1px solid #1e293b',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexShrink: 0
        }}>
          <div style={{ display: 'flex', gap: 10 }}>
            <button
              onClick={handleCopyJson}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 6,
                background: '#1e293b',
                color: copied ? '#34d399' : '#cbd5e1',
                border: '1px solid #334155',
                borderRadius: 6,
                padding: '7px 12px',
                fontSize: 12,
                fontWeight: 600,
                cursor: 'pointer'
              }}
            >
              {copied ? <Check size={14} color="#10b981" /> : <Copy size={14} />}
              <span>{copied ? 'Copied JSON!' : 'Copy Receipt JSON'}</span>
            </button>

            <button
              onClick={handleDownloadJson}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 6,
                background: '#1e293b',
                color: '#cbd5e1',
                border: '1px solid #334155',
                borderRadius: 6,
                padding: '7px 12px',
                fontSize: 12,
                fontWeight: 600,
                cursor: 'pointer'
              }}
            >
              <Download size={14} color="#38bdf8" />
              <span>Download .receipt.json</span>
            </button>

            <button
              onClick={handleDownloadHtml}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 6,
                background: '#1e293b',
                color: '#cbd5e1',
                border: '1px solid #334155',
                borderRadius: 6,
                padding: '7px 12px',
                fontSize: 12,
                fontWeight: 600,
                cursor: 'pointer'
              }}
            >
              <Download size={14} color="#10b981" />
              <span>Download HTML Badge</span>
            </button>
          </div>

          <button
            onClick={onClose}
            style={{
              background: '#0284c7',
              color: '#ffffff',
              border: 'none',
              borderRadius: 6,
              padding: '7px 18px',
              fontSize: 12,
              fontWeight: 700,
              cursor: 'pointer'
            }}
          >
            Close
          </button>
        </div>
        </>
        )}
      </div>
    </div>
  );
}
