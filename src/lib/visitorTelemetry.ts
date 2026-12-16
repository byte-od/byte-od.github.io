/**
 * Dual Telemetry Service: Real Human vs AI Agent Ingestion Counter
 * Tracks and distinguishes interactive human visitors from automated LLM agents,
 * answer engine crawlers (Perplexity, GPTBot, ClaudeBot), and llms.txt ingestions.
 * 
 * Powered by persistent live global telemetry with local session deduplication.
 */

export type TelemetryEventCode =
  | 'human_visit'
  | 'human_interaction'
  | 'agent_auto'
  | 'agent_manual'
  | 'agent_open_modal'
  | 'agent_copy'
  | 'agent_download';

export interface TelemetryEvent {
  id: string;
  type: 'human' | 'agent';
  code?: TelemetryEventCode;
  agentName?: string;
  label: string;
  timestamp: string;
  detail: string;
}

export interface TelemetryData {
  humanViews: number;
  agentViews: number;
  lastAgent: string;
  lastSeen: string;
  recentEvents: TelemetryEvent[];
  isLoading?: boolean;
}

const STORAGE_KEY = 'jcrf_telemetry_real_v2';
const SESSION_KEY = 'jcrf_session_counted_v2';

const API_BASE = 'https://countapi.mileshilliard.com/api/v1';
const KEY_HUMANS = 'byteod-portfolio-humans';
const KEY_AGENTS = 'byteod-portfolio-agents';

// Known AI agent / crawler user agents & signatures
const AGENT_SIGNATURES = [
  { match: 'gptbot', name: 'GPTBot (OpenAI)' },
  { match: 'chatgpt', name: 'ChatGPT-User' },
  { match: 'claudebot', name: 'ClaudeBot (Anthropic)' },
  { match: 'claude-web', name: 'Claude Web Scraper' },
  { match: 'perplexity', name: 'PerplexityBot (Search AI)' },
  { match: 'anthropic', name: 'Anthropic AI' },
  { match: 'google-extended', name: 'Google Gemini Crawler' },
  { match: 'cursor', name: 'Cursor IDE Agent' },
  { match: 'bytespider', name: 'ByteDance AI Spider' },
  { match: 'amazonbot', name: 'Amazon Bedrock Bot' },
  { match: 'headlesschrome', name: 'Headless Synthetic Agent' },
  { match: 'python-requests', name: 'Python Agent Script' },
  { match: 'curl', name: 'Developer CLI / cURL' },
  { match: 'wget', name: 'Wget Automated Ingest' },
];

function detectVisitorType(): { type: 'human' | 'agent'; name: string } {
  if (typeof window === 'undefined') return { type: 'human', name: 'Direct Ingest' };

  // 1. Headless / automated driver check
  if (navigator.webdriver) {
    return { type: 'agent', name: 'Headless Synthetic Runner' };
  }

  // 2. Query param inspection
  const search = window.location.search.toLowerCase();
  if (search.includes('agent') || search.includes('bot') || search.includes('llm')) {
    return { type: 'agent', name: 'Synthetic Agent (URL Flagged)' };
  }

  // 3. User agent inspection
  const ua = (navigator.userAgent || '').toLowerCase();
  for (const sig of AGENT_SIGNATURES) {
    if (ua.includes(sig.match)) {
      return { type: 'agent', name: sig.name };
    }
  }

  // 4. Default to human visitor
  return { type: 'human', name: 'Interactive Browser' };
}

function loadInitialData(): TelemetryData {
  if (typeof window === 'undefined') {
    return {
      humanViews: 1,
      agentViews: 1,
      lastAgent: 'Awaiting telemetry',
      lastSeen: 'Live',
      recentEvents: [],
      isLoading: true,
    };
  }

const LEGACY_FABRICATED_AGENTS = [
  'Claude-3.5-Sonnet',
  'GPT-4o Deep Research',
  'Perplexity Pro Engine',
  'Cursor AI Composer',
  'Gemini 2.0 Flash Agent',
  'Recruiting LLM Agent',
];

function isLegacyFabricatedAgent(val: string): boolean {
  return LEGACY_FABRICATED_AGENTS.some((n) => val === n || val.startsWith(`${n} (`));
}

function sanitizeAgentLabel(val: unknown): string {
  if (typeof val !== 'string' || !val.trim()) return 'Awaiting telemetry';
  const trimmed = val.trim();
  if (isLegacyFabricatedAgent(trimmed)) return 'llms.txt Dossier';
  return trimmed;
}

function sanitizeEvents(rawEvents: unknown): TelemetryEvent[] {
  if (!Array.isArray(rawEvents)) return [];
  const clean: TelemetryEvent[] = [];
  for (const item of rawEvents) {
    if (!item || typeof item !== 'object') continue;
    const obj = item as Record<string, unknown>;
    if (obj.type !== 'human' && obj.type !== 'agent') continue;
    if (typeof obj.label !== 'string' || typeof obj.timestamp !== 'string') continue;
    const label = isLegacyFabricatedAgent(obj.label.trim()) ? 'llms.txt Dossier' : obj.label;
    const detail = typeof obj.detail === 'string' ? obj.detail : '';
    const code = typeof obj.code === 'string' ? (obj.code as TelemetryEventCode) : undefined;
    const agentName =
      typeof obj.agentName === 'string' && !isLegacyFabricatedAgent(obj.agentName.trim())
        ? obj.agentName
        : undefined;
    clean.push({
      id: typeof obj.id === 'string' ? obj.id : `evt-${clean.length}`,
      type: obj.type,
      code,
      agentName,
      label,
      timestamp: obj.timestamp,
      detail,
    });
  }
  return clean.slice(0, 12);
}

  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === 'object') {
        const hv =
          typeof parsed.humanViews === 'number' && Number.isFinite(parsed.humanViews) && parsed.humanViews >= 0
            ? Math.floor(parsed.humanViews)
            : 1;
        const av =
          typeof parsed.agentViews === 'number' && Number.isFinite(parsed.agentViews) && parsed.agentViews >= 0
            ? Math.floor(parsed.agentViews)
            : 1;
        return {
          humanViews: hv,
          agentViews: av,
          lastAgent: sanitizeAgentLabel(parsed.lastAgent),
          lastSeen: typeof parsed.lastSeen === 'string' && parsed.lastSeen ? parsed.lastSeen : 'Live',
          recentEvents: sanitizeEvents(parsed.recentEvents),
          isLoading: false,
        };
      }
    }
  } catch {
    // Fallback
  }

  return {
    humanViews: 1,
    agentViews: 1,
    lastAgent: 'Awaiting telemetry',
    lastSeen: 'Live',
    recentEvents: [],
    isLoading: true,
  };
}

class TelemetryStore {
  private data: TelemetryData;
  private listeners: Set<(data: TelemetryData) => void> = new Set();
  private hasRecordedInitialView = false;

  constructor() {
    this.data = loadInitialData();
  }

  public getData(): TelemetryData {
    return this.data;
  }

  public subscribe(listener: (data: TelemetryData) => void): () => void {
    this.listeners.add(listener);
    listener(this.data);
    return () => this.listeners.delete(listener);
  }

  private notify() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(this.data));
    } catch {
      // ignore
    }
    this.listeners.forEach((fn) => fn(this.data));
  }

  /**
   * Consulta os números reais da API global remota
   */
  private async fetchRemoteCount(key: string, isHit: boolean): Promise<number | null> {
    try {
      const action = isHit ? 'hit' : 'get';
      const res = await fetch(`${API_BASE}/${action}/${key}`, {
        method: 'GET',
        headers: { Accept: 'application/json' },
      });
      if (!res.ok) return null;
      const json = await res.json();
      if (typeof json.value === 'number') {
        return json.value;
      }
      return null;
    } catch {
      return null;
    }
  }

  /**
   * Sincroniza a contagem com o servidor global de telemetria
   */
  public async syncWithRemote() {
    try {
      const [remoteHumans, remoteAgents] = await Promise.all([
        this.fetchRemoteCount(KEY_HUMANS, false),
        this.fetchRemoteCount(KEY_AGENTS, false),
      ]);

      let changed = false;
      const next = { ...this.data, isLoading: false };

      if (remoteHumans !== null && remoteHumans > 0) {
        next.humanViews = remoteHumans;
        changed = true;
      }

      if (remoteAgents !== null && remoteAgents > 0) {
        next.agentViews = remoteAgents;
        changed = true;
      }

      if (changed) {
        this.data = next;
        this.notify();
      }
    } catch (e) {
      console.warn('Remote telemetry sync failed:', e);
    }
  }

  /**
   * Registra a primeira visita real da sessão
   */
  public async recordInitialVisit() {
    if (this.hasRecordedInitialView || typeof window === 'undefined') return;
    this.hasRecordedInitialView = true;

    const isSessionAlreadyRecorded = sessionStorage.getItem(SESSION_KEY) === 'true';
    const detection = detectVisitorType();
    const nowTimeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

    if (!isSessionAlreadyRecorded) {
      sessionStorage.setItem(SESSION_KEY, 'true');

      if (detection.type === 'agent') {
        const newRemoteVal = await this.fetchRemoteCount(KEY_AGENTS, true);
        const newEvent: TelemetryEvent = {
          id: `a-${Date.now()}`,
          type: 'agent',
          code: 'agent_auto',
          agentName: detection.name,
          label: `${detection.name} Ingest`,
          timestamp: nowTimeStr,
          detail: 'Automated context ingestion',
        };

        this.data = {
          ...this.data,
          agentViews: newRemoteVal ?? this.data.agentViews + 1,
          lastAgent: detection.name,
          lastSeen: 'Just now',
          recentEvents: [newEvent, ...this.data.recentEvents.slice(0, 9)],
          isLoading: false,
        };
        this.notify();
        this.syncWithRemote();
      } else {
        const newRemoteVal = await this.fetchRemoteCount(KEY_HUMANS, true);
        const newEvent: TelemetryEvent = {
          id: `h-${Date.now()}`,
          type: 'human',
          code: 'human_visit',
          label: 'Interactive Human Session',
          timestamp: nowTimeStr,
          detail: 'Interactive portfolio browsing',
        };

        this.data = {
          ...this.data,
          humanViews: newRemoteVal ?? this.data.humanViews + 1,
          lastSeen: 'Just now',
          recentEvents: [newEvent, ...this.data.recentEvents.slice(0, 9)],
          isLoading: false,
        };
        this.notify();
        this.syncWithRemote();
      }
    } else {
      // Se a sessão já foi contada, apenas puxa os números globais atualizados
      this.syncWithRemote();
    }
  }

  public async recordHumanView() {
    const nowTimeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    const newRemoteVal = await this.fetchRemoteCount(KEY_HUMANS, true);

    const newEvent: TelemetryEvent = {
      id: `h-${Date.now()}`,
      type: 'human',
      code: 'human_interaction',
      label: 'Interactive Human Session',
      timestamp: nowTimeStr,
      detail: 'Direct portfolio interaction',
    };

    this.data = {
      ...this.data,
      humanViews: newRemoteVal ?? this.data.humanViews + 1,
      lastSeen: 'Now',
      recentEvents: [newEvent, ...this.data.recentEvents.slice(0, 9)],
    };
    this.notify();
  }

  public async recordAgentAction(
    action: 'view_page' | 'open_modal' | 'copy_llmstxt' | 'download_llmstxt',
    customAgentName?: string
  ) {
    const pickedAgent = customAgentName || 'llms.txt Dossier';
    let code: TelemetryEventCode = 'agent_manual';
    let detail = 'Accessed llms.txt dossier';
    if (action === 'open_modal') {
      code = 'agent_open_modal';
      detail = 'Opened AI agent dossier modal';
    } else if (action === 'copy_llmstxt') {
      code = 'agent_copy';
      detail = 'Copied llms.txt specification';
    } else if (action === 'download_llmstxt') {
      code = 'agent_download';
      detail = 'Downloaded llms.txt specification';
    }

    const nowTimeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    const newRemoteVal = await this.fetchRemoteCount(KEY_AGENTS, true);

    const newEvent: TelemetryEvent = {
      id: `a-${Date.now()}`,
      type: 'agent',
      code,
      agentName: customAgentName,
      label: pickedAgent,
      timestamp: nowTimeStr,
      detail,
    };

    this.data = {
      ...this.data,
      agentViews: newRemoteVal ?? this.data.agentViews + 1,
      lastAgent: `${pickedAgent} (${detail})`,
      lastSeen: 'Now',
      recentEvents: [newEvent, ...this.data.recentEvents.slice(0, 9)],
    };
    this.notify();
  }
}

export const visitorTelemetry = new TelemetryStore();
