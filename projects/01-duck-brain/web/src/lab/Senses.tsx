// What the duck senses, counted from meta.json: the IMU's sensors, one encoder per joint, the
// foot switches; and the observation they feed.
import type { DuckMeta, MicroMeta } from '@/sim/meta'

import { Section } from './ui'

function Line({ n, what, detail }: { n: number; what: string; detail: React.ReactNode }) {
  return (
    <div className="grid grid-cols-[2.25rem_1fr] items-baseline gap-x-2 py-1">
      <span className="text-right font-mono text-lg leading-none text-foreground">{n}</span>
      <div>
        <div className="text-[13px] text-foreground">{what}</div>
        <div className="font-mono text-[11px] text-muted-foreground">{detail}</div>
      </div>
    </div>
  )
}

export function Senses({ meta }: { meta: DuckMeta }) {
  const servo = meta.joints[0]?.servo.model ?? ''
  const pins = meta.feet.map((f) => f.switch_pin).filter(Boolean)
  const obs = meta.numbers.obs_dim as number
  const micro = meta.duck === 'micro' ? (meta as unknown as MicroMeta) : null
  return (
    <Section title="What it senses">
      {micro ? (
        <Line n={1} what="IMU: gyro + gravity direction" detail={`${meta.imu.real} on ${meta.imu.body} · bus ID ${micro.numbers.imu_bus_id} · ${meta.imu.real_ref}`} />
      ) : (
        <Line n={1} what={`IMU: ${meta.imu.sensors.join(' + ')}`} detail={`${meta.imu.real} · ${meta.imu.real_ref}`} />
      )}
      <Line n={meta.joints.length} what="joint encoders" detail={`one per ${servo} servo · angle + speed`} />
      {meta.feet_sensed && meta.feet.length > 0 && (
        <Line n={meta.feet.length} what={meta.feet_sensed} detail={`GPIO ${pins.join(', ')} · ${meta.feet_real_ref ?? ''}`} />
      )}
      {micro && (
        <>
          <p className="mt-2 font-mono text-[11px] text-muted-foreground">not in the observation:</p>
          <Line n={1} what="head IMU" detail={`${micro.head_imu.real} · ${micro.head_imu.real_ref}`} />
          <Line n={0} what="foot switches" detail="none on the robot · the sim's foot contact is drawn here only, the policy never sees it" />
        </>
      )}
      <p className="mt-2.5 text-[13px] text-muted-foreground">
        Each control step, <span className="font-mono text-foreground">{meta.control_hz}</span> times a second, the policy reads{' '}
        <span className="font-mono text-foreground">{obs}</span> numbers:
      </p>
      <p className="mt-1 font-mono text-[11px] leading-relaxed text-muted-foreground">
        {meta.observation.map((o) => `${o.name.replace(/_/g, ' ')} ${o.len}`).join(' · ')}
      </p>
    </Section>
  )
}
