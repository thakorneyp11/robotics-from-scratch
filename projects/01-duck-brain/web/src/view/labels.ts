// HTML labels over the 3D view, with leader lines, as the README's sensor_map.png lays them out:
// anchors left of the duck's centre get a label in a left column, the rest in a right column;
// within a column labels keep their anchors' order and are pushed apart so none overlap.
// Imperative (one DOM node per label, moved every frame), so React never re-renders per frame.

export interface Placed {
  id: string
  side: 'left' | 'right'
  y: number // label centre, px
}

export interface ColumnInput {
  id: string
  x: number // anchor, px
  y: number
}

/** Assign sides and spread labels vertically: at least `gap` px apart, inside [top, bottom]. */
export function spreadLabels(items: ColumnInput[], centreX: number, gap: number, top: number, bottom: number): Placed[] {
  const out: Placed[] = []
  for (const side of ['left', 'right'] as const) {
    const col = items.filter((it) => (side === 'left' ? it.x < centreX : it.x >= centreX)).sort((a, b) => a.y - b.y)
    const ys = col.map((it) => it.y)
    for (let i = 0; i < ys.length; i++) ys[i] = Math.max(ys[i], i ? ys[i - 1] + gap : top) // push down
    for (let i = ys.length - 1; i >= 0; i--) ys[i] = Math.min(ys[i], i < ys.length - 1 ? ys[i + 1] - gap : bottom) // then up
    for (let i = 0; i < ys.length; i++) ys[i] = Math.max(ys[i], top + i * gap) // too many: overflow downwards
    col.forEach((it, i) => out.push({ id: it.id, side, y: ys[i] }))
  }
  return out
}

export interface LabelSpec {
  id: string
  text: string
  tone: 'fg' | 'muted' | 'accent'
  leader: boolean // false: a small tag centred on its anchor (IMU axis letters)
}

interface LabelNode {
  el: HTMLDivElement
  line: SVGLineElement | null
  dot: SVGCircleElement | null
  spec: LabelSpec
  width: number
}

const SVG = 'http://www.w3.org/2000/svg'
const LABEL_H = 18 // px, one label row
const MARGIN = 12 // px from the view's edge
const GAP = 20 // px between the duck and a label column

export class LabelLayer {
  private readonly host: HTMLElement
  private readonly svg: SVGSVGElement
  private readonly nodes = new Map<string, LabelNode>()

  constructor(host: HTMLElement) {
    this.host = host
    this.svg = document.createElementNS(SVG, 'svg')
    this.svg.setAttribute('class', 'pointer-events-none absolute inset-0 h-full w-full overflow-visible')
    host.appendChild(this.svg)
  }

  /** Make the DOM match `specs` (added, removed or restyled labels). */
  set(specs: LabelSpec[]): void {
    const keep = new Set(specs.map((s) => s.id))
    for (const [id, n] of this.nodes) {
      if (keep.has(id)) continue
      n.el.remove()
      n.line?.remove()
      n.dot?.remove()
      this.nodes.delete(id)
    }
    for (const spec of specs) {
      let n = this.nodes.get(spec.id)
      if (!n) {
        const el = document.createElement('div')
        this.host.appendChild(el)
        const line = spec.leader ? document.createElementNS(SVG, 'line') : null
        const dot = spec.leader ? document.createElementNS(SVG, 'circle') : null
        if (line && dot) this.svg.append(line, dot)
        n = { el, line, dot, spec, width: 0 }
        this.nodes.set(spec.id, n)
      }
      const toneText = spec.tone === 'muted' ? 'text-muted-foreground' : 'text-foreground'
      const size = spec.leader ? 'text-[11px]' : 'text-[10px] text-muted-foreground'
      n.el.className = `pointer-events-none absolute left-0 top-0 whitespace-nowrap font-mono uppercase leading-none tracking-[var(--rfs-tracking)] ${size} ${spec.leader ? toneText : ''}`
      if (n.el.textContent !== spec.text) n.el.textContent = spec.text
      const stroke = spec.tone === 'accent' ? 'var(--rfs-accent)' : spec.tone === 'fg' ? 'var(--rfs-muted)' : 'var(--rfs-dim)'
      // CSS variables resolve in style properties, not in SVG presentation attributes
      if (n.line) {
        n.line.style.stroke = stroke
        n.line.style.strokeWidth = '1'
      }
      if (n.dot) {
        n.dot.style.fill = stroke
        n.dot.setAttribute('r', '2')
      }
      n.spec = spec
      n.width = 0 // measured on the next layout, when it is displayed
    }
  }

  /** Position every label for this frame. `anchors` maps id -> screen point (null: hidden);
   *  `span` is the duck's horizontal extent on screen, which the label columns stay outside of
   *  when the view is wide enough. Where they cannot (a narrow view), labels get a BG backing. */
  layout(
    anchors: Map<string, { x: number; y: number } | null>,
    width: number,
    height: number,
    span?: { minX: number; maxX: number },
  ): void {
    const lead: ColumnInput[] = []
    let minX = Infinity
    let maxX = -Infinity
    for (const [id, n] of this.nodes) {
      const p = anchors.get(id)
      const show = !!p && p.x > -50 && p.x < width + 50 && p.y > -50 && p.y < height + 50
      n.el.style.display = show ? '' : 'none'
      if (n.line) n.line.style.display = show ? '' : 'none'
      if (n.dot) n.dot.style.display = show ? '' : 'none'
      if (!show || !p) continue
      if (!n.width) n.width = n.el.offsetWidth
      if (!n.spec.leader) {
        n.el.style.transform = `translate(${Math.round(p.x - n.width / 2)}px, ${Math.round(p.y - 5)}px)`
        continue
      }
      lead.push({ id, x: p.x, y: p.y })
      minX = Math.min(minX, p.x)
      maxX = Math.max(maxX, p.x)
    }
    if (!lead.length) return
    const sMin = Math.min(minX, span?.minX ?? minX)
    const sMax = Math.max(maxX, span?.maxX ?? maxX)
    const centre = (minX + maxX) / 2
    const placed = spreadLabels(lead, centre, LABEL_H + 4, MARGIN + LABEL_H / 2, height - MARGIN - LABEL_H / 2)
    const widest = (side: 'left' | 'right') =>
      Math.max(0, ...placed.filter((p) => p.side === side).map((p) => this.nodes.get(p.id)!.width))
    // columns sit just outside the duck when there is room, else against the view's edges
    const leftEdge = Math.max(MARGIN + widest('left'), sMin - GAP)
    const rightEdge = Math.min(width - MARGIN - widest('right'), sMax + GAP)
    for (const p of placed) {
      const n = this.nodes.get(p.id)!
      const a = anchors.get(p.id)!
      const lx = p.side === 'left' ? leftEdge - n.width : rightEdge
      const over = lx < sMax && lx + n.width > sMin // the label lies over the duck
      n.el.classList.toggle('bg-background/85', over)
      n.el.style.transform = `translate(${Math.round(lx)}px, ${Math.round(p.y - 6)}px)`
      // the leader meets the label's nearest side and never runs through its text
      let ex: number
      let ey = p.y
      if (a.x < lx - 4) ex = lx - 4
      else if (a.x > lx + n.width + 4) ex = lx + n.width + 4
      else {
        ex = a.x
        ey = a.y < p.y ? p.y - 9 : p.y + 9
      }
      n.line!.setAttribute('x1', String(a.x))
      n.line!.setAttribute('y1', String(a.y))
      n.line!.setAttribute('x2', String(ex))
      n.line!.setAttribute('y2', String(ey))
      n.dot!.setAttribute('cx', String(a.x))
      n.dot!.setAttribute('cy', String(a.y))
    }
  }

  dispose(): void {
    for (const n of this.nodes.values()) n.el.remove()
    this.svg.remove()
    this.nodes.clear()
  }
}
