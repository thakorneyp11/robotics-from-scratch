// The selected part: its body, the joint that moves it, the servo on the robot and the actuator
// in the sim. Every value is read from meta.json (web_export.py: the compiled model and the
// pinned vendor sources); the file:line refs say where.
import type { BodyMeta, DuckMeta } from '@/sim/meta'

import { deg, num, vec } from './format'
import { Caps, Row } from './ui'

export function PartCard({ meta, body }: { meta: DuckMeta; body: BodyMeta | null }) {
  if (!body) {
    return (
      <div className="border-b border-border px-4 py-4">
        <Caps>Part</Caps>
        <p className="mt-2 text-sm text-muted-foreground">Click a part of the duck, or pick one from the list.</p>
      </div>
    )
  }
  const joint = meta.joints.find((j) => j.body_id === body.id) ?? null
  const parent = meta.bodies.find((b) => b.id === body.parent)
  const a = joint?.sim_actuator
  const refs = joint ? Object.entries(joint.refs) : []
  const onBase = !!parent?.free // the trunk: welded to the free-floating base body
  const imuHere = meta.imu.body_id === body.id || (onBase && meta.imu.body_id === parent?.id)

  return (
    // the lit panel: left ACCENT bar, text stays FG
    <div className="border-b border-l-2 border-b-border border-l-primary bg-card px-4 py-3.5" data-testid="part-card">
      <div className="flex items-baseline justify-between gap-3">
        <Caps>Part · {body.group}</Caps>
        <span className="font-mono text-[11px] text-muted-foreground">{body.name}</span>
      </div>
      <h2 className="mt-1.5 mb-2 text-lg font-semibold leading-tight text-foreground">{body.label}</h2>

      {joint && a ? (
        <>
          <Row k="Joint">
            {joint.name} · {joint.type}
          </Row>
          <Row k="Axis">
            {vec(joint.axis)} <span className="text-muted-foreground">(part frame)</span>
          </Row>
          <Row k="Range">
            {deg(joint.range[0])} … {deg(joint.range[1])}
          </Row>
          <Row k="Home">{deg(joint.home)}</Row>
          <div className="my-2 border-t border-border" />
          <Row k="Servo" mono={false}>
            {joint.servo.model} · <span className="font-mono">bus ID {joint.servo.bus_id}</span>
          </Row>
          <Row k="Firmware kp">{num(joint.servo.firmware_kp)}</Row>
          <div className="my-2 border-t border-border" />
          {joint.bam_actuator ? (
            <>
              <Row k="Sim actuator" mono={false}>
                BAM M6 model of the servo (replaces the MJCF's position actuator)
              </Row>
              <Row k="Force limit">
                {num(joint.bam_actuator.forcerange[0])} … {num(joint.bam_actuator.forcerange[1])} N·m
              </Row>
              <Row k="Armature">{num(joint.bam_actuator.armature)} kg·m²</Row>
              <Row k="Friction" mono={false}>
                {joint.bam_actuator.frictionloss}
              </Row>
            </>
          ) : (
            <>
              <Row k="Sim kp">{num(a.kp)} N·m/rad</Row>
              <Row k="Force limit">
                {num(a.forcerange[0])} … {num(a.forcerange[1])} N·m
              </Row>
              <Row k="Damping">{num(a.damping)} N·m·s/rad</Row>
              <Row k="Armature">{num(a.armature)} kg·m²</Row>
              <Row k="Friction loss">{num(a.frictionloss)} N·m</Row>
            </>
          )}
        </>
      ) : (
        <Row k="Joint" mono={false}>
          {onBase ? 'none · fixed to the free-floating base' : 'none'}
          {imuHere ? ' · carries the IMU' : ''}
        </Row>
      )}
      <div className="my-2 border-t border-border" />
      <Row k="Mass">{num(body.mass, 3)} kg</Row>

      {refs.length > 0 && (
        <div className="mt-3">
          <Caps>Sources</Caps>
          <ul className="mt-1.5 space-y-0.5 font-mono text-[11px] text-muted-foreground">
            {refs.map(([k, ref]) => (
              <li key={k} className="flex justify-between gap-3">
                <span>{k.replace(/_/g, ' ')}</span>
                <span>{ref}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}
