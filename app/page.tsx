'use client'

import React, { useState, useEffect, useRef, useCallback, useMemo } from 'react'
import { callAIAgent } from '@/lib/aiAgent'
import type { AIAgentResponse } from '@/lib/aiAgent'
import { getDocuments, uploadAndTrainDocument, deleteDocuments, crawlWebsite, validateFile } from '@/lib/ragKnowledgeBase'
import type { RAGDocument } from '@/lib/ragKnowledgeBase'
import { cn, generateUUID } from '@/lib/utils'
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Badge } from '@/components/ui/badge'
// Tabs not used directly (custom tab nav instead)
import { ScrollArea } from '@/components/ui/scroll-area'
import { Sheet, SheetContent, SheetHeader, SheetTitle, SheetDescription } from '@/components/ui/sheet'
import { Separator } from '@/components/ui/separator'
import { Switch } from '@/components/ui/switch'
import { Label } from '@/components/ui/label'
import { Skeleton } from '@/components/ui/skeleton'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
// Textarea and Progress available but unused in this build
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogDescription } from '@/components/ui/dialog'
import {
  HiOutlineChatBubbleLeftRight,
  HiOutlinePhone,
  HiOutlineChartBarSquare,
  HiOutlineCog6Tooth,
  HiOutlinePaperAirplane,
  HiOutlineMicrophone,
  HiOutlinePlusCircle,
  HiOutlineTrash,
  HiOutlineDocument,
  HiOutlineGlobeAlt,
  HiOutlineArrowPath,
  HiOutlineClock,
  HiOutlineSignal,
  HiOutlineEye,
  HiOutlineFunnel,
  HiOutlineCpuChip,
  HiOutlineSparkles,
  HiOutlineCloudArrowUp,
  HiOutlineSpeakerWave,
  HiOutlinePhoneArrowDownLeft,
  HiOutlinePhoneXMark,
} from 'react-icons/hi2'

// ============ CONSTANTS ============

const CHAT_AGENT_ID = '699c1e275b80a5af8619b6b7'
const VOICE_AGENT_ID = '699c1e37ac9e6df688570fab'
const RAG_ID = '699c1e18e9e49857cb77d0ee'

const THEME_VARS = {
  '--background': '0 0% 100%',
  '--foreground': '222 47% 11%',
  '--card': '0 0% 98%',
  '--card-foreground': '222 47% 11%',
  '--primary': '222 47% 11%',
  '--primary-foreground': '210 40% 98%',
  '--secondary': '210 40% 96%',
  '--secondary-foreground': '222 47% 11%',
  '--accent': '210 40% 92%',
  '--accent-foreground': '222 47% 11%',
  '--muted': '210 40% 94%',
  '--muted-foreground': '215 16% 47%',
  '--border': '214 32% 91%',
  '--destructive': '0 84% 60%',
  '--radius': '0.875rem',
} as React.CSSProperties

// ============ TYPES ============

interface ChatMessage {
  id: string
  role: 'user' | 'agent'
  content: string
  timestamp: string
  confidence?: string
  category?: string
}

interface ChatSession {
  id: string
  title: string
  messages: ChatMessage[]
  createdAt: string
}

interface VoiceTranscript {
  id: string
  role: 'user' | 'agent'
  text: string
  timestamp: string
}

interface InteractionRecord {
  id: string
  date: string
  channel: 'chat' | 'voice'
  queryPreview: string
  status: 'active' | 'resolved'
  duration: string
  fullTranscript: string[]
  confidence?: string
  category?: string
}

// ============ HELPERS ============

function formatTime(iso: string): string {
  try {
    const d = new Date(iso)
    return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
  } catch {
    return ''
  }
}

function formatDate(iso: string): string {
  try {
    const d = new Date(iso)
    return d.toLocaleDateString([], { month: 'short', day: 'numeric', year: 'numeric' })
  } catch {
    return ''
  }
}

function formatInline(text: string): React.ReactNode {
  const parts = text.split(/\*\*(.*?)\*\*/g)
  if (parts.length === 1) return text
  return parts.map((part, i) =>
    i % 2 === 1 ? (
      <strong key={i} className="font-semibold">{part}</strong>
    ) : (
      <React.Fragment key={i}>{part}</React.Fragment>
    )
  )
}

function renderMarkdown(text: string) {
  if (!text) return null
  return (
    <div className="space-y-1.5">
      {text.split('\n').map((line, i) => {
        if (line.startsWith('### '))
          return <h4 key={i} className="font-semibold text-sm mt-3 mb-1">{line.slice(4)}</h4>
        if (line.startsWith('## '))
          return <h3 key={i} className="font-semibold text-base mt-3 mb-1">{line.slice(3)}</h3>
        if (line.startsWith('# '))
          return <h2 key={i} className="font-bold text-lg mt-4 mb-2">{line.slice(2)}</h2>
        if (line.startsWith('- ') || line.startsWith('* '))
          return <li key={i} className="ml-4 list-disc text-sm">{formatInline(line.slice(2))}</li>
        if (/^\d+\.\s/.test(line))
          return <li key={i} className="ml-4 list-decimal text-sm">{formatInline(line.replace(/^\d+\.\s/, ''))}</li>
        if (!line.trim()) return <div key={i} className="h-1" />
        return <p key={i} className="text-sm leading-relaxed">{formatInline(line)}</p>
      })}
    </div>
  )
}

function parseAgentResponse(result: AIAgentResponse) {
  if (!result.success) return { text: result.error || 'An error occurred', confidence: 'low', category: 'other' }
  const agentResult = result?.response?.result
  if (!agentResult) return { text: 'No response received', confidence: 'low', category: 'other' }
  let responseText = ''
  let confidence = 'medium'
  let category = 'general'
  if (typeof agentResult === 'string') {
    try {
      const parsed = JSON.parse(agentResult)
      responseText = parsed.response || parsed.text || parsed.message || agentResult
      confidence = parsed.confidence || 'medium'
      category = parsed.category || 'general'
    } catch {
      responseText = agentResult
    }
  } else if (typeof agentResult === 'object') {
    responseText = agentResult.response || agentResult.text || agentResult.message || ''
    confidence = agentResult.confidence || 'medium'
    category = agentResult.category || 'general'
  }
  return { text: responseText, confidence, category }
}

function getConfidenceBadgeClass(confidence: string): string {
  switch (confidence?.toLowerCase()) {
    case 'high': return 'bg-emerald-100 text-emerald-700 border-emerald-200'
    case 'medium': return 'bg-amber-100 text-amber-700 border-amber-200'
    case 'low': return 'bg-red-100 text-red-700 border-red-200'
    default: return 'bg-muted text-muted-foreground'
  }
}

function getCategoryColor(category: string): string {
  switch (category?.toLowerCase()) {
    case 'product': return 'bg-blue-100 text-blue-700'
    case 'billing': return 'bg-purple-100 text-purple-700'
    case 'technical': return 'bg-orange-100 text-orange-700'
    case 'policy': return 'bg-teal-100 text-teal-700'
    case 'general': return 'bg-slate-100 text-slate-700'
    default: return 'bg-muted text-muted-foreground'
  }
}

// ============ SAMPLE DATA ============

function getSampleChatMessages(): ChatMessage[] {
  const now = new Date()
  return [
    { id: 's1', role: 'user', content: 'What are your return policies for electronics?', timestamp: new Date(now.getTime() - 300000).toISOString() },
    { id: 's2', role: 'agent', content: 'Our electronics return policy allows returns within 30 days of purchase. The item must be in its original packaging with all accessories included. For defective items, we offer a full refund or replacement. Please note that opened software and digital downloads are non-refundable.\n\n**Key points:**\n- 30-day return window\n- Original packaging required\n- Defective items eligible for full refund\n- Digital purchases are final', timestamp: new Date(now.getTime() - 290000).toISOString(), confidence: 'high', category: 'policy' },
    { id: 's3', role: 'user', content: 'How do I track my order?', timestamp: new Date(now.getTime() - 200000).toISOString() },
    { id: 's4', role: 'agent', content: 'You can track your order through several methods:\n\n1. **Order Confirmation Email** - Click the tracking link in your confirmation email\n2. **Account Dashboard** - Log into your account and go to "My Orders"\n3. **Customer Support** - Contact us with your order number\n\nTracking information is usually available within 24 hours of shipment.', timestamp: new Date(now.getTime() - 190000).toISOString(), confidence: 'high', category: 'general' },
    { id: 's5', role: 'user', content: 'Can I change my billing address?', timestamp: new Date(now.getTime() - 100000).toISOString() },
    { id: 's6', role: 'agent', content: 'Yes, you can update your billing address in your account settings. Navigate to **Account > Billing Information** and click "Edit Address." Changes will apply to future orders. For pending orders, please contact support to update the billing address before the order ships.', timestamp: new Date(now.getTime() - 90000).toISOString(), confidence: 'medium', category: 'billing' },
  ]
}

function getSampleInteractions(): InteractionRecord[] {
  const now = new Date()
  return [
    { id: 'i1', date: new Date(now.getTime() - 3600000).toISOString(), channel: 'chat', queryPreview: 'What are your return policies for electronics?', status: 'resolved', duration: '2m 15s', fullTranscript: ['User: What are your return policies for electronics?', 'Agent: Our electronics return policy allows returns within 30 days...'], confidence: 'high', category: 'policy' },
    { id: 'i2', date: new Date(now.getTime() - 7200000).toISOString(), channel: 'voice', queryPreview: 'Need help with account password reset', status: 'resolved', duration: '4m 30s', fullTranscript: ['User: I need to reset my password', 'Agent: I can help you with that. Let me guide you through the process...'], confidence: 'high', category: 'technical' },
    { id: 'i3', date: new Date(now.getTime() - 10800000).toISOString(), channel: 'chat', queryPreview: 'How do I upgrade my subscription plan?', status: 'resolved', duration: '1m 45s', fullTranscript: ['User: How do I upgrade my subscription plan?', 'Agent: You can upgrade from your account dashboard under Billing...'], confidence: 'high', category: 'billing' },
    { id: 'i4', date: new Date(now.getTime() - 14400000).toISOString(), channel: 'chat', queryPreview: 'Product compatibility question about Model X', status: 'active', duration: '3m 10s', fullTranscript: ['User: Is Model X compatible with the Z accessory?', 'Agent: Let me check that for you...'], confidence: 'medium', category: 'product' },
    { id: 'i5', date: new Date(now.getTime() - 18000000).toISOString(), channel: 'voice', queryPreview: 'Shipping delay inquiry for order #12345', status: 'resolved', duration: '5m 20s', fullTranscript: ['User: My order seems delayed', 'Agent: I apologize for the inconvenience. Let me look into that...'], confidence: 'high', category: 'general' },
  ]
}

// ============ ERROR BOUNDARY ============

class ErrorBoundary extends React.Component<
  { children: React.ReactNode },
  { hasError: boolean; error: string }
> {
  constructor(props: { children: React.ReactNode }) {
    super(props)
    this.state = { hasError: false, error: '' }
  }
  static getDerivedStateFromError(error: Error) {
    return { hasError: true, error: error.message }
  }
  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen flex items-center justify-center bg-background text-foreground">
          <div className="text-center p-8 max-w-md">
            <h2 className="text-xl font-semibold mb-2">Something went wrong</h2>
            <p className="text-muted-foreground mb-4 text-sm">{this.state.error}</p>
            <button onClick={() => this.setState({ hasError: false, error: '' })} className="px-4 py-2 bg-primary text-primary-foreground rounded-md text-sm">Try again</button>
          </div>
        </div>
      )
    }
    return this.props.children
  }
}

// ============ SUB-COMPONENTS ============

function TypingIndicator() {
  return (
    <div className="flex items-center gap-1 px-4 py-3">
      <div className="w-2 h-2 rounded-full bg-muted-foreground/40 animate-bounce" style={{ animationDelay: '0ms' }} />
      <div className="w-2 h-2 rounded-full bg-muted-foreground/40 animate-bounce" style={{ animationDelay: '150ms' }} />
      <div className="w-2 h-2 rounded-full bg-muted-foreground/40 animate-bounce" style={{ animationDelay: '300ms' }} />
    </div>
  )
}

function VoiceWaveform({ status }: { status: string }) {
  const barCount = 7
  const isActive = status === 'listening' || status === 'speaking'
  return (
    <div className="flex items-center justify-center gap-1 h-24">
      {Array.from({ length: barCount }).map((_, i) => {
        const baseHeight = isActive ? (status === 'speaking' ? 60 : 36) : 12
        const delay = i * 0.12
        return (
          <div
            key={i}
            className={cn(
              'w-1.5 rounded-full transition-all duration-300',
              status === 'speaking' ? 'bg-primary' : status === 'listening' ? 'bg-blue-500' : 'bg-muted-foreground/30'
            )}
            style={{
              height: `${baseHeight + (isActive ? Math.sin((i + 1) * 0.8) * 16 : 0)}px`,
              animation: isActive ? `pulse 0.8s ease-in-out ${delay}s infinite alternate` : 'none',
            }}
          />
        )
      })}
    </div>
  )
}

function MetricCard({ icon, value, label, accent }: { icon: React.ReactNode; value: string | number; label: string; accent?: string }) {
  return (
    <Card className="bg-card/80 backdrop-blur-md border border-border shadow-md hover:shadow-lg transition-shadow duration-300">
      <CardContent className="p-5">
        <div className="flex items-start justify-between">
          <div className="space-y-2">
            <p className="text-muted-foreground text-xs font-medium uppercase tracking-wide">{label}</p>
            <p className="text-2xl font-semibold text-foreground">{value}</p>
          </div>
          <div className={cn('p-2.5 rounded-xl', accent || 'bg-secondary')}>{icon}</div>
        </div>
      </CardContent>
    </Card>
  )
}

function AgentStatusPanel({ activeAgentId }: { activeAgentId: string | null }) {
  const agents = [
    { id: CHAT_AGENT_ID, name: 'Chat Support Agent', purpose: 'Text-based customer inquiries via knowledge base' },
    { id: VOICE_AGENT_ID, name: 'Voice Support Agent', purpose: 'Voice-based customer calls with spoken answers' },
  ]
  return (
    <Card className="bg-card/80 backdrop-blur-md border border-border shadow-sm">
      <CardHeader className="pb-3 pt-4 px-4">
        <CardTitle className="text-sm font-medium flex items-center gap-2">
          <HiOutlineCpuChip className="w-4 h-4 text-muted-foreground" />
          Agent Status
        </CardTitle>
      </CardHeader>
      <CardContent className="px-4 pb-4 space-y-2">
        {agents.map((agent) => (
          <div key={agent.id} className="flex items-center gap-2.5 text-xs">
            <div className={cn('w-2 h-2 rounded-full flex-shrink-0', activeAgentId === agent.id ? 'bg-emerald-500 animate-pulse' : 'bg-muted-foreground/30')} />
            <div className="min-w-0">
              <p className="font-medium text-foreground truncate">{agent.name}</p>
              <p className="text-muted-foreground truncate">{agent.purpose}</p>
            </div>
          </div>
        ))}
      </CardContent>
    </Card>
  )
}

// ============ MAIN PAGE ============

export default function Page() {
  // -- Global state --
  const [activeTab, setActiveTab] = useState('chat')
  const [sampleData, setSampleData] = useState(false)
  const [activeAgentId, setActiveAgentId] = useState<string | null>(null)
  const [kbOpen, setKbOpen] = useState(false)

  // -- Chat state --
  const [chatSessions, setChatSessions] = useState<ChatSession[]>(() => {
    const id = generateUUID()
    return [{ id, title: 'New Conversation', messages: [], createdAt: new Date().toISOString() }]
  })
  const [activeSessionIndex, setActiveSessionIndex] = useState(0)
  const [chatInput, setChatInput] = useState('')
  const [chatLoading, setChatLoading] = useState(false)
  const chatScrollRef = useRef<HTMLDivElement>(null)
  const [sessionIdMap, setSessionIdMap] = useState<Record<string, string>>(() => {
    const id = chatSessions[0]?.id
    return id ? { [id]: generateUUID() } : {}
  })

  // -- Voice state --
  const [voiceStatus, setVoiceStatus] = useState<'ready' | 'connecting' | 'listening' | 'processing' | 'speaking'>('ready')
  const [voiceTranscripts, setVoiceTranscripts] = useState<VoiceTranscript[]>([])
  const wsRef = useRef<WebSocket | null>(null)
  const audioContextRef = useRef<AudioContext | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const processorRef = useRef<ScriptProcessorNode | null>(null)
  const nextPlayTimeRef = useRef(0)
  const isMutedRef = useRef(false)
  const [isMuted, setIsMuted] = useState(false)
  const voiceScrollRef = useRef<HTMLDivElement>(null)

  // -- Dashboard state --
  const [interactions, setInteractions] = useState<InteractionRecord[]>([])
  const [metrics, setMetrics] = useState({ totalConversations: 0, activeSessions: 0, avgResponseTime: '0s', chatCount: 0, voiceCount: 0 })
  const [channelFilter, setChannelFilter] = useState('all')
  const [statusFilter, setStatusFilter] = useState('all')
  const [selectedInteraction, setSelectedInteraction] = useState<InteractionRecord | null>(null)
  const [detailsOpen, setDetailsOpen] = useState(false)

  // -- KB state --
  const [kbDocuments, setKbDocuments] = useState<RAGDocument[]>([])
  const [kbLoading, setKbLoading] = useState(false)
  const [kbUploading, setKbUploading] = useState(false)
  const [kbCrawlUrl, setKbCrawlUrl] = useState('')
  const [kbCrawling, setKbCrawling] = useState(false)
  const [kbMessage, setKbMessage] = useState('')
  const fileInputRef = useRef<HTMLInputElement>(null)

  // -- Response time tracking --
  const responseTimesRef = useRef<number[]>([])

  // -- Muted ref sync --
  useEffect(() => {
    isMutedRef.current = isMuted
  }, [isMuted])

  // -- Sample data effect --
  useEffect(() => {
    if (sampleData) {
      const sampleMessages = getSampleChatMessages()
      setChatSessions(prev => {
        const updated = [...prev]
        if (updated.length > 0) {
          updated[0] = { ...updated[0], title: 'Return Policy Inquiry', messages: sampleMessages }
        }
        return updated
      })
      setInteractions(getSampleInteractions())
      setMetrics({ totalConversations: 12, activeSessions: 2, avgResponseTime: '1.8s', chatCount: 8, voiceCount: 4 })
    } else {
      setChatSessions(prev => {
        const updated = [...prev]
        if (updated.length > 0) {
          updated[0] = { ...updated[0], messages: [] }
        }
        return updated
      })
      setInteractions([])
      setMetrics({ totalConversations: 0, activeSessions: 0, avgResponseTime: '0s', chatCount: 0, voiceCount: 0 })
    }
  }, [sampleData])

  // -- Scroll chat to bottom --
  useEffect(() => {
    if (chatScrollRef.current) {
      chatScrollRef.current.scrollTop = chatScrollRef.current.scrollHeight
    }
  }, [chatSessions, activeSessionIndex, chatLoading])

  // -- Scroll voice transcripts --
  useEffect(() => {
    if (voiceScrollRef.current) {
      voiceScrollRef.current.scrollTop = voiceScrollRef.current.scrollHeight
    }
  }, [voiceTranscripts])

  // -- Active session --
  const activeSession = chatSessions[activeSessionIndex] || chatSessions[0]
  const activeMessages = activeSession?.messages || []

  // ============ CHAT FUNCTIONS ============

  const handleSendMessage = useCallback(async () => {
    if (!chatInput.trim() || chatLoading) return
    const userMsg: ChatMessage = {
      id: generateUUID(),
      role: 'user',
      content: chatInput.trim(),
      timestamp: new Date().toISOString(),
    }
    const currentInput = chatInput.trim()
    setChatInput('')
    setChatSessions(prev => {
      const updated = [...prev]
      const session = updated[activeSessionIndex]
      if (session) {
        session.messages = [...session.messages, userMsg]
        if (session.messages.length === 1) {
          session.title = currentInput.slice(0, 40) + (currentInput.length > 40 ? '...' : '')
        }
      }
      return updated
    })
    setChatLoading(true)
    setActiveAgentId(CHAT_AGENT_ID)
    const startTime = Date.now()
    try {
      const sid = activeSession?.id ? (sessionIdMap[activeSession.id] || generateUUID()) : generateUUID()
      const result = await callAIAgent(currentInput, CHAT_AGENT_ID, { session_id: sid })
      const elapsed = ((Date.now() - startTime) / 1000)
      responseTimesRef.current.push(elapsed)
      const parsed = parseAgentResponse(result)
      const agentMsg: ChatMessage = {
        id: generateUUID(),
        role: 'agent',
        content: parsed.text,
        timestamp: new Date().toISOString(),
        confidence: parsed.confidence,
        category: parsed.category,
      }
      setChatSessions(prev => {
        const updated = [...prev]
        const session = updated[activeSessionIndex]
        if (session) {
          session.messages = [...session.messages, agentMsg]
        }
        return updated
      })
      // Track interaction
      const interaction: InteractionRecord = {
        id: generateUUID(),
        date: new Date().toISOString(),
        channel: 'chat',
        queryPreview: currentInput.slice(0, 60) + (currentInput.length > 60 ? '...' : ''),
        status: 'resolved',
        duration: `${elapsed.toFixed(1)}s`,
        fullTranscript: [`User: ${currentInput}`, `Agent: ${parsed.text}`],
        confidence: parsed.confidence,
        category: parsed.category,
      }
      setInteractions(prev => [interaction, ...prev])
      setMetrics(prev => {
        const total = prev.totalConversations + 1
        const chatC = prev.chatCount + 1
        const times = responseTimesRef.current
        const avg = times.length > 0 ? (times.reduce((a, b) => a + b, 0) / times.length).toFixed(1) + 's' : '0s'
        return { ...prev, totalConversations: total, chatCount: chatC, avgResponseTime: avg }
      })
    } catch {
      const errorMsg: ChatMessage = {
        id: generateUUID(),
        role: 'agent',
        content: 'Sorry, I encountered an error processing your request. Please try again.',
        timestamp: new Date().toISOString(),
        confidence: 'low',
        category: 'other',
      }
      setChatSessions(prev => {
        const updated = [...prev]
        const session = updated[activeSessionIndex]
        if (session) {
          session.messages = [...session.messages, errorMsg]
        }
        return updated
      })
    } finally {
      setChatLoading(false)
      setActiveAgentId(null)
    }
  }, [chatInput, chatLoading, activeSessionIndex, activeSession, sessionIdMap])

  const handleNewChat = useCallback(() => {
    const newId = generateUUID()
    const newSession: ChatSession = {
      id: newId,
      title: 'New Conversation',
      messages: [],
      createdAt: new Date().toISOString(),
    }
    setChatSessions(prev => [...prev, newSession])
    setSessionIdMap(prev => ({ ...prev, [newId]: generateUUID() }))
    setActiveSessionIndex(chatSessions.length)
  }, [chatSessions.length])

  // ============ VOICE FUNCTIONS ============

  const startVoiceCall = useCallback(async () => {
    try {
      setVoiceStatus('connecting')
      setActiveAgentId(VOICE_AGENT_ID)
      setVoiceTranscripts([])
      nextPlayTimeRef.current = 0

      // 1. Start session
      const sessionRes = await fetch('https://voice-sip.studio.lyzr.ai/session/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ agentId: VOICE_AGENT_ID }),
      })
      if (!sessionRes.ok) {
        throw new Error('Failed to start voice session')
      }
      const sessionData = await sessionRes.json()
      const wsUrl = sessionData?.wsUrl
      const sampleRate = sessionData?.audioConfig?.sampleRate || 24000
      if (!wsUrl) throw new Error('No WebSocket URL received')

      // 2. Get microphone
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { sampleRate, echoCancellation: true, noiseSuppression: true } })
      streamRef.current = stream

      // 3. Set up AudioContext
      const audioContext = new AudioContext({ sampleRate })
      audioContextRef.current = audioContext
      const source = audioContext.createMediaStreamSource(stream)
      const processor = audioContext.createScriptProcessor(4096, 1, 1)
      processorRef.current = processor

      // Connect through silent GainNode (avoid echo)
      const silentGain = audioContext.createGain()
      silentGain.gain.value = 0
      silentGain.connect(audioContext.destination)
      source.connect(processor)
      processor.connect(silentGain)

      // 4. Connect WebSocket
      const ws = new WebSocket(wsUrl)
      wsRef.current = ws

      ws.onopen = () => {
        setVoiceStatus('listening')
        // Send audio from mic
        processor.onaudioprocess = (e) => {
          if (isMutedRef.current) return
          if (ws.readyState !== WebSocket.OPEN) return
          const inputData = e.inputBuffer.getChannelData(0)
          // Convert Float32 to PCM16
          const pcm16 = new Int16Array(inputData.length)
          for (let i = 0; i < inputData.length; i++) {
            const s = Math.max(-1, Math.min(1, inputData[i]))
            pcm16[i] = s < 0 ? s * 0x8000 : s * 0x7FFF
          }
          // Convert to base64
          const uint8 = new Uint8Array(pcm16.buffer)
          let binary = ''
          for (let i = 0; i < uint8.length; i++) {
            binary += String.fromCharCode(uint8[i])
          }
          const base64 = btoa(binary)
          ws.send(JSON.stringify({ type: 'audio', audio: base64, sampleRate }))
        }
      }

      ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data)
          if (msg.type === 'audio' && msg.audio && audioContextRef.current) {
            setVoiceStatus('speaking')
            // Decode base64 PCM16 audio
            const binaryStr = atob(msg.audio)
            const bytes = new Uint8Array(binaryStr.length)
            for (let i = 0; i < binaryStr.length; i++) {
              bytes[i] = binaryStr.charCodeAt(i)
            }
            const pcm16 = new Int16Array(bytes.buffer)
            const float32 = new Float32Array(pcm16.length)
            for (let i = 0; i < pcm16.length; i++) {
              float32[i] = pcm16[i] / 32768
            }
            const playbackRate = msg.sampleRate || sampleRate
            const audioBuffer = audioContextRef.current.createBuffer(1, float32.length, playbackRate)
            audioBuffer.copyToChannel(float32, 0)
            const sourceNode = audioContextRef.current.createBufferSource()
            sourceNode.buffer = audioBuffer
            sourceNode.connect(audioContextRef.current.destination)

            // Schedule sequentially
            const now = audioContextRef.current.currentTime
            const startTime = Math.max(now, nextPlayTimeRef.current)
            sourceNode.start(startTime)
            nextPlayTimeRef.current = startTime + audioBuffer.duration
            sourceNode.onended = () => {
              if (audioContextRef.current && audioContextRef.current.currentTime >= nextPlayTimeRef.current - 0.05) {
                setVoiceStatus('listening')
              }
            }
          } else if (msg.type === 'transcript') {
            const transcript: VoiceTranscript = {
              id: generateUUID(),
              role: msg.role === 'agent' ? 'agent' : 'user',
              text: msg.text || msg.transcript || '',
              timestamp: new Date().toISOString(),
            }
            if (transcript.text) {
              setVoiceTranscripts(prev => [...prev, transcript])
            }
          } else if (msg.type === 'thinking') {
            setVoiceStatus('processing')
          } else if (msg.type === 'clear') {
            // Agent interrupted, reset playback queue
            nextPlayTimeRef.current = 0
          } else if (msg.type === 'error') {
            setVoiceTranscripts(prev => [...prev, {
              id: generateUUID(),
              role: 'agent',
              text: `Error: ${msg.message || 'Unknown error'}`,
              timestamp: new Date().toISOString(),
            }])
          }
        } catch {
          // ignore parse errors
        }
      }

      ws.onclose = () => {
        endVoiceCall()
      }

      ws.onerror = () => {
        setVoiceStatus('ready')
        setActiveAgentId(null)
      }
    } catch (err) {
      setVoiceStatus('ready')
      setActiveAgentId(null)
      setVoiceTranscripts(prev => [...prev, {
        id: generateUUID(),
        role: 'agent',
        text: `Failed to start call: ${err instanceof Error ? err.message : 'Unknown error'}`,
        timestamp: new Date().toISOString(),
      }])
    }
  }, [])

  const endVoiceCall = useCallback(() => {
    if (wsRef.current) {
      wsRef.current.close()
      wsRef.current = null
    }
    if (processorRef.current) {
      processorRef.current.disconnect()
      processorRef.current = null
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(t => t.stop())
      streamRef.current = null
    }
    if (audioContextRef.current) {
      audioContextRef.current.close()
      audioContextRef.current = null
    }
    nextPlayTimeRef.current = 0
    setVoiceStatus('ready')
    setActiveAgentId(null)

    // Track voice interaction
    if (voiceTranscripts.length > 0) {
      const interaction: InteractionRecord = {
        id: generateUUID(),
        date: new Date().toISOString(),
        channel: 'voice',
        queryPreview: voiceTranscripts[0]?.text?.slice(0, 60) || 'Voice call',
        status: 'resolved',
        duration: `${voiceTranscripts.length * 3}s`,
        fullTranscript: voiceTranscripts.map(t => `${t.role === 'user' ? 'User' : 'Agent'}: ${t.text}`),
      }
      setInteractions(prev => [interaction, ...prev])
      setMetrics(prev => ({
        ...prev,
        totalConversations: prev.totalConversations + 1,
        voiceCount: prev.voiceCount + 1,
      }))
    }
  }, [voiceTranscripts])

  // ============ KB FUNCTIONS ============

  const loadDocuments = useCallback(async () => {
    setKbLoading(true)
    try {
      const response = await getDocuments(RAG_ID)
      if (response?.success && Array.isArray(response?.documents)) {
        setKbDocuments(response.documents)
      }
    } catch {
      // silent
    } finally {
      setKbLoading(false)
    }
  }, [])

  const handleFileUpload = useCallback(async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    const validation = validateFile(file)
    if (!validation.valid) {
      setKbMessage(validation.error || 'Invalid file')
      return
    }
    setKbUploading(true)
    setKbMessage('')
    try {
      const result = await uploadAndTrainDocument(RAG_ID, file)
      if (result?.success) {
        setKbMessage('Document uploaded and training started')
        await loadDocuments()
      } else {
        setKbMessage(result?.message || 'Upload failed')
      }
    } catch {
      setKbMessage('Upload failed')
    } finally {
      setKbUploading(false)
      if (fileInputRef.current) fileInputRef.current.value = ''
    }
  }, [loadDocuments])

  const handleDeleteDoc = useCallback(async (docId: string) => {
    if (!docId) return
    try {
      await deleteDocuments(RAG_ID, [docId])
      await loadDocuments()
    } catch {
      // silent
    }
  }, [loadDocuments])

  const handleCrawl = useCallback(async () => {
    if (!kbCrawlUrl.trim()) return
    setKbCrawling(true)
    setKbMessage('')
    try {
      const result = await crawlWebsite(RAG_ID, kbCrawlUrl.trim())
      if (result?.success) {
        setKbMessage('Website crawl started successfully')
        setKbCrawlUrl('')
        await loadDocuments()
      } else {
        setKbMessage(result?.message || 'Crawl failed')
      }
    } catch {
      setKbMessage('Crawl failed')
    } finally {
      setKbCrawling(false)
    }
  }, [kbCrawlUrl, loadDocuments])

  useEffect(() => {
    if (kbOpen) {
      loadDocuments()
    }
  }, [kbOpen, loadDocuments])

  // ============ DASHBOARD FILTERS ============

  const filteredInteractions = useMemo(() => {
    return interactions.filter(item => {
      if (channelFilter !== 'all' && item.channel !== channelFilter) return false
      if (statusFilter !== 'all' && item.status !== statusFilter) return false
      return true
    })
  }, [interactions, channelFilter, statusFilter])

  // ============ VOICE STATUS LABEL ============

  const voiceStatusLabel = useMemo(() => {
    switch (voiceStatus) {
      case 'ready': return 'Ready'
      case 'connecting': return 'Connecting...'
      case 'listening': return 'Listening...'
      case 'processing': return 'Processing...'
      case 'speaking': return 'Speaking...'
      default: return 'Ready'
    }
  }, [voiceStatus])

  // ============ RENDER ============

  return (
    <ErrorBoundary>
      <div style={{ ...THEME_VARS, background: 'linear-gradient(135deg, hsl(210 20% 97%) 0%, hsl(220 25% 95%) 35%, hsl(200 20% 96%) 70%, hsl(230 15% 97%) 100%)' } as React.CSSProperties} className="min-h-screen bg-background text-foreground font-sans">
        <div className="min-h-screen">

          {/* ===== TOP NAVIGATION BAR ===== */}
          <header className="sticky top-0 z-50 bg-white/75 backdrop-blur-2xl border-b border-border shadow-sm">
            <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
              <div className="flex items-center justify-between h-16">
                {/* Logo */}
                <div className="flex items-center gap-3">
                  <div className="p-2 bg-primary rounded-xl">
                    <HiOutlinePhone className="w-5 h-5 text-primary-foreground" />
                  </div>
                  <h1 className="text-xl font-semibold tracking-tight text-foreground">OmniServe</h1>
                </div>

                {/* Tab Nav */}
                <nav className="hidden sm:flex items-center gap-1 bg-secondary/60 rounded-xl p-1">
                  {[
                    { key: 'chat', label: 'Chat', icon: <HiOutlineChatBubbleLeftRight className="w-4 h-4" /> },
                    { key: 'voice', label: 'Voice', icon: <HiOutlineSpeakerWave className="w-4 h-4" /> },
                    { key: 'dashboard', label: 'Dashboard', icon: <HiOutlineChartBarSquare className="w-4 h-4" /> },
                  ].map(tab => (
                    <button
                      key={tab.key}
                      onClick={() => setActiveTab(tab.key)}
                      className={cn(
                        'flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-all duration-200',
                        activeTab === tab.key
                          ? 'bg-white text-foreground shadow-sm'
                          : 'text-muted-foreground hover:text-foreground'
                      )}
                    >
                      {tab.icon}
                      {tab.label}
                    </button>
                  ))}
                </nav>

                {/* Right Actions */}
                <div className="flex items-center gap-4">
                  <div className="flex items-center gap-2">
                    <Label htmlFor="sample-toggle" className="text-xs text-muted-foreground">Sample Data</Label>
                    <Switch id="sample-toggle" checked={sampleData} onCheckedChange={setSampleData} />
                  </div>
                  <Button variant="ghost" size="icon" onClick={() => setKbOpen(true)} className="rounded-xl">
                    <HiOutlineCog6Tooth className="w-5 h-5" />
                  </Button>
                </div>
              </div>

              {/* Mobile Tab Nav */}
              <div className="sm:hidden flex items-center gap-1 pb-3 bg-secondary/60 rounded-xl p-1">
                {[
                  { key: 'chat', label: 'Chat', icon: <HiOutlineChatBubbleLeftRight className="w-4 h-4" /> },
                  { key: 'voice', label: 'Voice', icon: <HiOutlineSpeakerWave className="w-4 h-4" /> },
                  { key: 'dashboard', label: 'Dashboard', icon: <HiOutlineChartBarSquare className="w-4 h-4" /> },
                ].map(tab => (
                  <button
                    key={tab.key}
                    onClick={() => setActiveTab(tab.key)}
                    className={cn(
                      'flex-1 flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium transition-all duration-200',
                      activeTab === tab.key
                        ? 'bg-white text-foreground shadow-sm'
                        : 'text-muted-foreground hover:text-foreground'
                    )}
                  >
                    {tab.icon}
                    {tab.label}
                  </button>
                ))}
              </div>
            </div>
          </header>

          {/* ===== MAIN CONTENT ===== */}
          <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">

            {/* ===== CHAT TAB ===== */}
            {activeTab === 'chat' && (
              <div className="grid grid-cols-1 lg:grid-cols-4 gap-6" style={{ height: 'calc(100vh - 160px)' }}>
                {/* Sidebar: Previous Conversations */}
                <div className="lg:col-span-1">
                  <Card className="bg-card/80 backdrop-blur-md border border-border shadow-md h-full flex flex-col">
                    <CardHeader className="pb-3 px-4 pt-4">
                      <div className="flex items-center justify-between">
                        <CardTitle className="text-sm font-medium">Conversations</CardTitle>
                        <Button variant="ghost" size="sm" onClick={handleNewChat} className="h-8 px-2">
                          <HiOutlinePlusCircle className="w-4 h-4 mr-1" />
                          <span className="text-xs">New</span>
                        </Button>
                      </div>
                    </CardHeader>
                    <ScrollArea className="flex-1 px-2 pb-2">
                      <div className="space-y-1">
                        {chatSessions.map((session, idx) => (
                          <button
                            key={session.id}
                            onClick={() => setActiveSessionIndex(idx)}
                            className={cn(
                              'w-full text-left px-3 py-2.5 rounded-lg text-sm transition-colors',
                              idx === activeSessionIndex
                                ? 'bg-primary/10 text-foreground font-medium'
                                : 'text-muted-foreground hover:bg-secondary/60'
                            )}
                          >
                            <p className="truncate">{session.title}</p>
                            <p className="text-xs text-muted-foreground mt-0.5">{session.messages.length} messages</p>
                          </button>
                        ))}
                      </div>
                    </ScrollArea>
                    <div className="p-3 border-t border-border">
                      <AgentStatusPanel activeAgentId={activeAgentId} />
                    </div>
                  </Card>
                </div>

                {/* Chat Main */}
                <div className="lg:col-span-3">
                  <Card className="bg-card/80 backdrop-blur-md border border-border shadow-md h-full flex flex-col">
                    {/* Chat Header */}
                    <CardHeader className="pb-3 px-5 pt-4 border-b border-border">
                      <div className="flex items-center justify-between">
                        <div>
                          <CardTitle className="text-base font-medium">{activeSession?.title || 'Chat Support'}</CardTitle>
                          <CardDescription className="text-xs mt-0.5">Powered by AI knowledge base</CardDescription>
                        </div>
                        {activeAgentId === CHAT_AGENT_ID && (
                          <Badge variant="secondary" className="text-xs gap-1">
                            <div className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" />
                            Processing
                          </Badge>
                        )}
                      </div>
                    </CardHeader>

                    {/* Messages Area */}
                    <div ref={chatScrollRef} className="flex-1 overflow-y-auto px-5 py-4 space-y-4">
                      {activeMessages.length === 0 && !chatLoading && (
                        <div className="flex flex-col items-center justify-center h-full text-center py-16">
                          <div className="w-16 h-16 rounded-2xl bg-secondary flex items-center justify-center mb-4">
                            <HiOutlineChatBubbleLeftRight className="w-8 h-8 text-muted-foreground" />
                          </div>
                          <h3 className="text-lg font-medium text-foreground mb-2">Start a Conversation</h3>
                          <p className="text-sm text-muted-foreground max-w-sm">Ask any question about our products, policies, billing, or technical support. Our AI agent will find the best answer from our knowledge base.</p>
                        </div>
                      )}

                      {activeMessages.map((msg) => (
                        <div key={msg.id} className={cn('flex', msg.role === 'user' ? 'justify-end' : 'justify-start')}>
                          <div className={cn('max-w-[80%] space-y-1.5', msg.role === 'user' ? 'items-end' : 'items-start')}>
                            <div className="flex items-center gap-2 mb-1">
                              {msg.role === 'agent' && <HiOutlineCpuChip className="w-3.5 h-3.5 text-muted-foreground" />}
                              <span className="text-xs text-muted-foreground">{msg.role === 'user' ? 'You' : 'Agent'}</span>
                              <span className="text-xs text-muted-foreground">{formatTime(msg.timestamp)}</span>
                            </div>
                            <div className={cn(
                              'rounded-2xl px-4 py-3 shadow-sm',
                              msg.role === 'user'
                                ? 'bg-primary text-primary-foreground rounded-br-md'
                                : 'bg-white border border-border rounded-bl-md'
                            )}>
                              {msg.role === 'agent' ? renderMarkdown(msg.content) : <p className="text-sm leading-relaxed">{msg.content}</p>}
                            </div>
                            {msg.role === 'agent' && (msg.confidence || msg.category) && (
                              <div className="flex items-center gap-2 mt-1">
                                {msg.confidence && (
                                  <span className={cn('text-xs px-2 py-0.5 rounded-full border font-medium', getConfidenceBadgeClass(msg.confidence))}>
                                    {msg.confidence}
                                  </span>
                                )}
                                {msg.category && (
                                  <span className={cn('text-xs px-2 py-0.5 rounded-full font-medium', getCategoryColor(msg.category))}>
                                    {msg.category}
                                  </span>
                                )}
                              </div>
                            )}
                          </div>
                        </div>
                      ))}

                      {chatLoading && (
                        <div className="flex justify-start">
                          <div className="bg-white border border-border rounded-2xl rounded-bl-md shadow-sm">
                            <TypingIndicator />
                          </div>
                        </div>
                      )}
                    </div>

                    {/* Input Bar */}
                    <div className="p-4 border-t border-border">
                      <div className="flex items-center gap-3">
                        <Input
                          placeholder="Type your question..."
                          value={chatInput}
                          onChange={(e) => setChatInput(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' && !e.shiftKey) {
                              e.preventDefault()
                              handleSendMessage()
                            }
                          }}
                          disabled={chatLoading}
                          className="flex-1 bg-white/80 border-border rounded-xl h-11"
                        />
                        <Button onClick={handleSendMessage} disabled={chatLoading || !chatInput.trim()} className="rounded-xl h-11 px-4">
                          {chatLoading ? (
                            <HiOutlineArrowPath className="w-4 h-4 animate-spin" />
                          ) : (
                            <HiOutlinePaperAirplane className="w-4 h-4" />
                          )}
                        </Button>
                      </div>
                    </div>
                  </Card>
                </div>
              </div>
            )}

            {/* ===== VOICE TAB ===== */}
            {activeTab === 'voice' && (
              <div className="max-w-3xl mx-auto space-y-6" style={{ minHeight: 'calc(100vh - 160px)' }}>
                {/* Voice Main Card */}
                <Card className="bg-card/80 backdrop-blur-md border border-border shadow-md">
                  <CardContent className="p-8 flex flex-col items-center">
                    {/* Status Indicator */}
                    <div className="mb-6 flex items-center gap-2">
                      <div className={cn(
                        'w-3 h-3 rounded-full',
                        voiceStatus === 'ready' ? 'bg-muted-foreground/40' :
                        voiceStatus === 'connecting' ? 'bg-amber-500 animate-pulse' :
                        voiceStatus === 'listening' ? 'bg-blue-500 animate-pulse' :
                        voiceStatus === 'processing' ? 'bg-amber-500 animate-pulse' :
                        'bg-emerald-500 animate-pulse'
                      )} />
                      <span className="text-sm font-medium text-foreground">{voiceStatusLabel}</span>
                    </div>

                    {/* Waveform Visualizer */}
                    <div className="mb-8">
                      <VoiceWaveform status={voiceStatus} />
                    </div>

                    {/* Call Controls */}
                    <div className="flex items-center gap-4">
                      {voiceStatus === 'ready' ? (
                        <Button onClick={startVoiceCall} size="lg" className="rounded-2xl h-14 px-8 gap-3 text-base shadow-lg hover:shadow-xl transition-shadow">
                          <HiOutlinePhoneArrowDownLeft className="w-5 h-5" />
                          Start Call
                        </Button>
                      ) : (
                        <>
                          <Button
                            variant={isMuted ? 'destructive' : 'secondary'}
                            size="icon"
                            className="rounded-full w-12 h-12"
                            onClick={() => setIsMuted(prev => !prev)}
                          >
                            <HiOutlineMicrophone className="w-5 h-5" />
                          </Button>
                          <Button
                            variant="destructive"
                            onClick={endVoiceCall}
                            size="lg"
                            className="rounded-2xl h-14 px-8 gap-3 text-base shadow-lg"
                          >
                            <HiOutlinePhoneXMark className="w-5 h-5" />
                            End Call
                          </Button>
                        </>
                      )}
                    </div>

                    {isMuted && voiceStatus !== 'ready' && (
                      <p className="text-xs text-destructive mt-3">Microphone muted</p>
                    )}
                  </CardContent>
                </Card>

                {/* Transcript Panel */}
                <Card className="bg-card/80 backdrop-blur-md border border-border shadow-md">
                  <CardHeader className="pb-3 px-5 pt-4">
                    <CardTitle className="text-sm font-medium flex items-center gap-2">
                      <HiOutlineDocument className="w-4 h-4 text-muted-foreground" />
                      Live Transcript
                    </CardTitle>
                  </CardHeader>
                  <CardContent className="px-5 pb-5">
                    <div ref={voiceScrollRef} className="h-64 overflow-y-auto rounded-xl bg-white/50 border border-border p-4">
                      {voiceTranscripts.length === 0 ? (
                        <div className="flex flex-col items-center justify-center h-full text-center">
                          <HiOutlineMicrophone className="w-8 h-8 text-muted-foreground/40 mb-3" />
                          <p className="text-sm text-muted-foreground">
                            {voiceStatus === 'ready'
                              ? 'Start a call to begin the conversation'
                              : 'Listening for speech...'}
                          </p>
                        </div>
                      ) : (
                        <div className="space-y-3">
                          {voiceTranscripts.map((t) => (
                            <div key={t.id} className={cn('flex', t.role === 'user' ? 'justify-end' : 'justify-start')}>
                              <div className={cn(
                                'max-w-[80%] rounded-2xl px-4 py-2.5 text-sm',
                                t.role === 'user'
                                  ? 'bg-primary text-primary-foreground rounded-br-md'
                                  : 'bg-secondary border border-border rounded-bl-md'
                              )}>
                                {t.text}
                              </div>
                            </div>
                          ))}
                          {voiceStatus === 'processing' && (
                            <div className="flex justify-start">
                              <div className="bg-secondary border border-border rounded-2xl rounded-bl-md px-4 py-2.5">
                                <TypingIndicator />
                              </div>
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  </CardContent>
                </Card>

                {/* Agent Status */}
                <AgentStatusPanel activeAgentId={activeAgentId} />
              </div>
            )}

            {/* ===== DASHBOARD TAB ===== */}
            {activeTab === 'dashboard' && (
              <div className="space-y-6">
                {/* Metrics Row */}
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                  <MetricCard
                    icon={<HiOutlineChatBubbleLeftRight className="w-5 h-5 text-foreground" />}
                    value={metrics.totalConversations}
                    label="Total Conversations"
                    accent="bg-blue-100"
                  />
                  <MetricCard
                    icon={<HiOutlineSignal className="w-5 h-5 text-foreground" />}
                    value={metrics.activeSessions}
                    label="Active Sessions"
                    accent="bg-emerald-100"
                  />
                  <MetricCard
                    icon={<HiOutlineClock className="w-5 h-5 text-foreground" />}
                    value={metrics.avgResponseTime}
                    label="Avg Response Time"
                    accent="bg-amber-100"
                  />
                  <MetricCard
                    icon={<HiOutlineSparkles className="w-5 h-5 text-foreground" />}
                    value={`${metrics.chatCount} / ${metrics.voiceCount}`}
                    label="Chat / Voice Split"
                    accent="bg-purple-100"
                  />
                </div>

                {/* Interaction History */}
                <Card className="bg-card/80 backdrop-blur-md border border-border shadow-md">
                  <CardHeader className="px-5 pt-5 pb-3">
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                      <CardTitle className="text-base font-medium">Interaction History</CardTitle>
                      <div className="flex items-center gap-2">
                        <Select value={channelFilter} onValueChange={setChannelFilter}>
                          <SelectTrigger className="w-[120px] h-8 text-xs bg-white/80 rounded-lg">
                            <SelectValue placeholder="Channel" />
                          </SelectTrigger>
                          <SelectContent>
                            <SelectItem value="all">All Channels</SelectItem>
                            <SelectItem value="chat">Chat</SelectItem>
                            <SelectItem value="voice">Voice</SelectItem>
                          </SelectContent>
                        </Select>
                        <Select value={statusFilter} onValueChange={setStatusFilter}>
                          <SelectTrigger className="w-[120px] h-8 text-xs bg-white/80 rounded-lg">
                            <SelectValue placeholder="Status" />
                          </SelectTrigger>
                          <SelectContent>
                            <SelectItem value="all">All Status</SelectItem>
                            <SelectItem value="active">Active</SelectItem>
                            <SelectItem value="resolved">Resolved</SelectItem>
                          </SelectContent>
                        </Select>
                      </div>
                    </div>
                  </CardHeader>
                  <CardContent className="px-5 pb-5">
                    {filteredInteractions.length === 0 ? (
                      <div className="text-center py-12">
                        <HiOutlineFunnel className="w-10 h-10 text-muted-foreground/30 mx-auto mb-3" />
                        <p className="text-sm text-muted-foreground">
                          {interactions.length === 0
                            ? 'No interactions yet. Start a chat or voice call to see history here.'
                            : 'No interactions match the current filters.'}
                        </p>
                      </div>
                    ) : (
                      <div className="overflow-x-auto">
                        <Table>
                          <TableHeader>
                            <TableRow>
                              <TableHead className="text-xs font-medium">Date</TableHead>
                              <TableHead className="text-xs font-medium">Channel</TableHead>
                              <TableHead className="text-xs font-medium">Query Preview</TableHead>
                              <TableHead className="text-xs font-medium">Status</TableHead>
                              <TableHead className="text-xs font-medium">Duration</TableHead>
                              <TableHead className="text-xs font-medium w-10"></TableHead>
                            </TableRow>
                          </TableHeader>
                          <TableBody>
                            {filteredInteractions.map((item) => (
                              <TableRow
                                key={item.id}
                                className="cursor-pointer hover:bg-secondary/40 transition-colors"
                                onClick={() => { setSelectedInteraction(item); setDetailsOpen(true) }}
                              >
                                <TableCell className="text-xs text-muted-foreground whitespace-nowrap">{formatDate(item.date)}</TableCell>
                                <TableCell>
                                  <Badge variant="secondary" className={cn('text-xs', item.channel === 'chat' ? 'bg-blue-100 text-blue-700' : 'bg-teal-100 text-teal-700')}>
                                    {item.channel === 'chat' ? <HiOutlineChatBubbleLeftRight className="w-3 h-3 mr-1" /> : <HiOutlineSpeakerWave className="w-3 h-3 mr-1" />}
                                    {item.channel}
                                  </Badge>
                                </TableCell>
                                <TableCell className="text-sm max-w-xs truncate">{item.queryPreview}</TableCell>
                                <TableCell>
                                  <Badge variant="secondary" className={cn('text-xs', item.status === 'active' ? 'bg-emerald-100 text-emerald-700' : 'bg-muted text-muted-foreground')}>
                                    {item.status}
                                  </Badge>
                                </TableCell>
                                <TableCell className="text-xs text-muted-foreground">{item.duration}</TableCell>
                                <TableCell>
                                  <HiOutlineEye className="w-4 h-4 text-muted-foreground" />
                                </TableCell>
                              </TableRow>
                            ))}
                          </TableBody>
                        </Table>
                      </div>
                    )}
                  </CardContent>
                </Card>

                {/* Agent Status */}
                <AgentStatusPanel activeAgentId={activeAgentId} />
              </div>
            )}
          </main>

          {/* ===== INTERACTION DETAIL SHEET ===== */}
          <Sheet open={detailsOpen} onOpenChange={setDetailsOpen}>
            <SheetContent className="w-full sm:max-w-lg bg-card">
              <SheetHeader>
                <SheetTitle className="text-base font-medium">Interaction Details</SheetTitle>
                <SheetDescription className="text-xs text-muted-foreground">Full transcript and metadata</SheetDescription>
              </SheetHeader>
              {selectedInteraction && (
                <div className="mt-6 space-y-4">
                  <div className="grid grid-cols-2 gap-4">
                    <div>
                      <p className="text-xs text-muted-foreground mb-1">Channel</p>
                      <Badge variant="secondary" className={cn('text-xs', selectedInteraction.channel === 'chat' ? 'bg-blue-100 text-blue-700' : 'bg-teal-100 text-teal-700')}>
                        {selectedInteraction.channel}
                      </Badge>
                    </div>
                    <div>
                      <p className="text-xs text-muted-foreground mb-1">Status</p>
                      <Badge variant="secondary" className={cn('text-xs', selectedInteraction.status === 'active' ? 'bg-emerald-100 text-emerald-700' : 'bg-muted text-muted-foreground')}>
                        {selectedInteraction.status}
                      </Badge>
                    </div>
                    <div>
                      <p className="text-xs text-muted-foreground mb-1">Date</p>
                      <p className="text-sm">{formatDate(selectedInteraction.date)}</p>
                    </div>
                    <div>
                      <p className="text-xs text-muted-foreground mb-1">Duration</p>
                      <p className="text-sm">{selectedInteraction.duration}</p>
                    </div>
                    {selectedInteraction.confidence && (
                      <div>
                        <p className="text-xs text-muted-foreground mb-1">Confidence</p>
                        <span className={cn('text-xs px-2 py-0.5 rounded-full border font-medium', getConfidenceBadgeClass(selectedInteraction.confidence))}>
                          {selectedInteraction.confidence}
                        </span>
                      </div>
                    )}
                    {selectedInteraction.category && (
                      <div>
                        <p className="text-xs text-muted-foreground mb-1">Category</p>
                        <span className={cn('text-xs px-2 py-0.5 rounded-full font-medium', getCategoryColor(selectedInteraction.category))}>
                          {selectedInteraction.category}
                        </span>
                      </div>
                    )}
                  </div>

                  <Separator />

                  <div>
                    <p className="text-xs text-muted-foreground mb-3 font-medium">Full Transcript</p>
                    <ScrollArea className="h-[400px] rounded-xl bg-white/50 border border-border p-4">
                      <div className="space-y-3">
                        {Array.isArray(selectedInteraction.fullTranscript) && selectedInteraction.fullTranscript.map((line, idx) => {
                          const isUser = line.startsWith('User:')
                          return (
                            <div key={idx} className={cn('flex', isUser ? 'justify-end' : 'justify-start')}>
                              <div className={cn(
                                'max-w-[85%] rounded-2xl px-4 py-2.5 text-sm',
                                isUser
                                  ? 'bg-primary text-primary-foreground rounded-br-md'
                                  : 'bg-secondary border border-border rounded-bl-md'
                              )}>
                                {renderMarkdown(line.replace(/^(User|Agent):\s*/, ''))}
                              </div>
                            </div>
                          )
                        })}
                      </div>
                    </ScrollArea>
                  </div>
                </div>
              )}
            </SheetContent>
          </Sheet>

          {/* ===== KNOWLEDGE BASE DIALOG ===== */}
          <Dialog open={kbOpen} onOpenChange={setKbOpen}>
            <DialogContent className="max-w-lg bg-card">
              <DialogHeader>
                <DialogTitle className="text-base font-medium flex items-center gap-2">
                  <HiOutlineCog6Tooth className="w-5 h-5" />
                  Knowledge Base Management
                </DialogTitle>
                <DialogDescription className="text-xs text-muted-foreground">
                  Upload documents or crawl websites to train the AI agents.
                </DialogDescription>
              </DialogHeader>

              <div className="space-y-5 mt-2">
                {/* Upload Section */}
                <div className="space-y-3">
                  <Label className="text-sm font-medium">Upload Document</Label>
                  <p className="text-xs text-muted-foreground">Supported formats: PDF, DOCX, TXT</p>
                  <div className="flex items-center gap-2">
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept=".pdf,.docx,.txt"
                      onChange={handleFileUpload}
                      className="hidden"
                    />
                    <Button
                      variant="secondary"
                      onClick={() => fileInputRef.current?.click()}
                      disabled={kbUploading}
                      className="rounded-xl gap-2"
                    >
                      {kbUploading ? (
                        <HiOutlineArrowPath className="w-4 h-4 animate-spin" />
                      ) : (
                        <HiOutlineCloudArrowUp className="w-4 h-4" />
                      )}
                      {kbUploading ? 'Uploading...' : 'Choose File'}
                    </Button>
                  </div>
                </div>

                <Separator />

                {/* Crawl Section */}
                <div className="space-y-3">
                  <Label className="text-sm font-medium">Crawl Website</Label>
                  <div className="flex items-center gap-2">
                    <Input
                      placeholder="https://example.com"
                      value={kbCrawlUrl}
                      onChange={(e) => setKbCrawlUrl(e.target.value)}
                      className="flex-1 bg-white/80 border-border rounded-xl h-10"
                    />
                    <Button
                      onClick={handleCrawl}
                      disabled={kbCrawling || !kbCrawlUrl.trim()}
                      className="rounded-xl gap-2"
                    >
                      {kbCrawling ? (
                        <HiOutlineArrowPath className="w-4 h-4 animate-spin" />
                      ) : (
                        <HiOutlineGlobeAlt className="w-4 h-4" />
                      )}
                      Crawl
                    </Button>
                  </div>
                </div>

                {/* Status Message */}
                {kbMessage && (
                  <div className={cn('text-xs px-3 py-2 rounded-lg', kbMessage.includes('failed') || kbMessage.includes('Invalid') ? 'bg-red-50 text-red-700' : 'bg-emerald-50 text-emerald-700')}>
                    {kbMessage}
                  </div>
                )}

                <Separator />

                {/* Documents List */}
                <div className="space-y-3">
                  <div className="flex items-center justify-between">
                    <Label className="text-sm font-medium">Documents</Label>
                    <Button variant="ghost" size="sm" onClick={loadDocuments} disabled={kbLoading} className="h-7 px-2 text-xs">
                      <HiOutlineArrowPath className={cn('w-3.5 h-3.5 mr-1', kbLoading && 'animate-spin')} />
                      Refresh
                    </Button>
                  </div>

                  <ScrollArea className="h-48 rounded-xl border border-border bg-white/50 p-3">
                    {kbLoading ? (
                      <div className="space-y-2">
                        <Skeleton className="h-10 w-full rounded-lg" />
                        <Skeleton className="h-10 w-full rounded-lg" />
                        <Skeleton className="h-10 w-3/4 rounded-lg" />
                      </div>
                    ) : kbDocuments.length === 0 ? (
                      <div className="flex flex-col items-center justify-center h-full text-center py-6">
                        <HiOutlineDocument className="w-8 h-8 text-muted-foreground/30 mb-2" />
                        <p className="text-xs text-muted-foreground">No documents uploaded yet</p>
                      </div>
                    ) : (
                      <div className="space-y-2">
                        {kbDocuments.map((doc, idx) => (
                          <div key={doc?.id || idx} className="flex items-center justify-between bg-secondary/40 rounded-lg px-3 py-2">
                            <div className="flex items-center gap-2 min-w-0">
                              <HiOutlineDocument className="w-4 h-4 text-muted-foreground flex-shrink-0" />
                              <div className="min-w-0">
                                <p className="text-xs font-medium truncate">{doc?.fileName || 'Untitled'}</p>
                                <p className="text-xs text-muted-foreground">{doc?.fileType || 'unknown'} {doc?.status ? `- ${doc.status}` : ''}</p>
                              </div>
                            </div>
                            {doc?.id && (
                              <Button variant="ghost" size="icon" className="h-7 w-7 flex-shrink-0" onClick={() => handleDeleteDoc(doc.id as string)}>
                                <HiOutlineTrash className="w-3.5 h-3.5 text-destructive" />
                              </Button>
                            )}
                          </div>
                        ))}
                      </div>
                    )}
                  </ScrollArea>
                </div>
              </div>
            </DialogContent>
          </Dialog>

        </div>
      </div>
    </ErrorBoundary>
  )
}
