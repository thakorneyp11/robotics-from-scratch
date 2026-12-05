// window.__lab: what the headless checks read (status, mode, live numbers). Each mode sets its own.
export interface LabHook {
  status: 'ready'
  mode: 'dissect' | 'puppet' | 'walk' | 'compare'
  [key: string]: unknown
}

declare global {
  interface Window {
    __lab?: LabHook
  }
}
