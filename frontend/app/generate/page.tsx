"use client";

import { Download, Film, Palette, RefreshCw, Sparkles, Trash2, Upload } from "lucide-react";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useRef, useState } from "react";

import { errorText, useToast } from "@/components/toast";
import { Badge, Button, Card, CardHeader, cx, EmptyState, Field, Input, PageHeader, ProgressBar, Select, Spinner, Toggle } from "@/components/ui";
import { api, uploadFile, useApi } from "@/lib/api";
import { relativeTime } from "@/lib/format";
import type { Generation, ReferenceStyle } from "@/lib/types";

const DURATIONS = [
  ["", "Automatisch (uit stijl, of 3 sec)"],
  ["2", "2 seconden"],
  ["3", "3 seconden"],
  ["4", "4 seconden"],
  ["5", "5 seconden"],
] as const;

const SOURCE_LABEL: Record<string, string> = { pexels: "Pexels", pixabay: "Pixabay", wikimedia: "Wikimedia Commons" };
const MOTION_LABEL: Record<string, string> = { static: "rustig", subtle: "licht bewegend", dynamic: "dynamisch" };

function StyleUpload({ onDone }: { onDone: () => void }) {
  const toast = useToast();
  const ref = useRef<HTMLInputElement>(null);
  const [name, setName] = useState("");
  const [progress, setProgress] = useState<number | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  async function pick(file: File | undefined) {
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    if (name.trim()) form.append("name", name.trim());
    setProgress(0);
    try {
      await uploadFile("/api/styles/analyze", form, (f) => {
        setProgress(f);
        if (f >= 1) setAnalyzing(true);
      });
      toast("Stijl geanalyseerd");
      setName("");
      onDone();
    } catch (e) {
      toast(errorText(e), "error");
    } finally {
      setProgress(null);
      setAnalyzing(false);
      if (ref.current) ref.current.value = "";
    }
  }
  const busy = progress !== null;
  return (
    <div className="flex flex-wrap items-center gap-2">
      <input ref={ref} type="file" accept="video/*" className="hidden" onChange={(e) => pick(e.target.files?.[0])} />
      <Input className="max-w-[220px]" placeholder="Naam (optioneel)" value={name} disabled={busy} onChange={(e) => setName(e.target.value)} />
      <Button size="sm" variant="secondary" icon={<Upload className="size-3.5" />} loading={busy} disabled={busy} onClick={() => ref.current?.click()}>
        {analyzing ? "Analyseren…" : busy ? `${Math.round((progress ?? 0) * 100)}%` : "Referentievideo analyseren"}
      </Button>
    </div>
  );
}

function StyleCard({ style, selected, onSelect }: { style: ReferenceStyle; selected: boolean; onSelect: () => void }) {
  const p = style.profile;
  return (
    <button
      type="button"
      onClick={onSelect}
      className={cx(
        "w-full rounded-xl border p-3 text-left transition",
        selected ? "border-fire/60 bg-fire/5" : "border-line hover:border-line-2",
      )}
    >
      <p className="truncate text-sm font-semibold">{style.name}</p>
      <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
        <Badge tone="neutral">{p.avg_shot_seconds.toFixed(1)}s / shot</Badge>
        <Badge tone="neutral">{MOTION_LABEL[p.motion] ?? p.motion}</Badge>
        {p.captions.band !== "none" ? (
          <Badge tone="neutral">
            <span className="inline-block size-2 rounded-full border border-line-2" style={{ background: p.captions.dominant_color }} />
            captions {p.captions.band}
          </Badge>
        ) : (
          <Badge tone="muted">geen captions herkend</Badge>
        )}
      </div>
    </button>
  );
}

function ScenesList({ scenes }: { scenes: Generation["scenes"] }) {
  if (!scenes.length) return null;
  return (
    <div className="space-y-2">
      <p className="text-sm font-semibold">
        Scènes <span className="font-normal text-muted">· {scenes.length}</span>
      </p>
      <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
        {scenes.map((s) => (
          <div key={s.index} className="flex gap-2 rounded-lg border border-line p-2 text-xs">
            <div className="h-16 w-10 shrink-0 overflow-hidden rounded-md bg-panel-2">
              {s.footage?.preview_url ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img src={s.footage.preview_url} alt="" className="size-full object-cover" />
              ) : (
                <div className="flex size-full items-center justify-center text-muted">
                  <Film className="size-3.5" />
                </div>
              )}
            </div>
            <div className="min-w-0 flex-1 space-y-1">
              <p className="line-clamp-2">{s.text}</p>
              {s.footage ? (
                <Badge tone="neutral">{SOURCE_LABEL[s.footage.source] ?? s.footage.source}</Badge>
              ) : (
                <Badge tone="warning">{s.footage_error ?? "geen beeldmateriaal"}</Badge>
              )}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

function Result({ gen, onChange, onDelete }: { gen: Generation; onChange: (g: Generation) => void; onDelete: () => void }) {
  const toast = useToast();
  const busy = gen.status === "queued" || gen.status === "planning" || gen.status === "rendering";
  async function regenerate() {
    try {
      onChange(await api<Generation>(`/api/generations/${gen.id}/regenerate`, { method: "POST" }));
    } catch (e) {
      toast(errorText(e), "error");
    }
  }
  return (
    <div className="space-y-4">
      <Card className="p-4">
        <CardHeader title={gen.topic || gen.script.split("\n")[0]} subtitle={gen.topic ? "Vanuit onderwerp — script door AI geschreven" : "Eigen script"} />
        {busy && (
          <div className="mt-4 space-y-2">
            <p className="flex items-center gap-2 text-sm">
              <Spinner /> Video wordt gegenereerd… {gen.stage ? <span className="text-muted">{gen.stage}</span> : null}
            </p>
            <ProgressBar value={gen.progress} />
          </div>
        )}
        {gen.status === "failed" && <p className="mt-4 rounded-lg border border-bad/30 bg-bad/10 p-3 text-sm text-bad">{gen.error}</p>}
        {gen.status === "ready" && gen.video_url && (
          <div className="mt-4 grid gap-4 sm:grid-cols-[minmax(0,320px)_1fr]">
            <div className="mx-auto aspect-[9/16] w-full max-w-[320px] overflow-hidden rounded-2xl border border-line bg-black">
              <video key={gen.video_url} src={gen.video_url} poster={gen.thumbnail_url ?? undefined} className="size-full" controls playsInline autoPlay muted loop />
            </div>
            <div className="space-y-3 text-sm">
              <p className="text-muted">
                {gen.result?.duration?.toFixed(1)} s · {gen.result?.scenes_rendered} scènes
                {gen.result?.music ? ` · muziek: ${gen.result.music}` : " · geen muziek"}
              </p>
              <Badge tone="info">Geen voice-over — eigen geluid van het beeldmateriaal{gen.result?.music ? " + muziek" : ""}</Badge>
              <div className="flex flex-wrap gap-2">
                <Button variant="fire" icon={<RefreshCw className="size-4" />} onClick={regenerate}>Opnieuw genereren</Button>
                <a href={gen.download_url ?? "#"} className="inline-flex h-10 items-center gap-2 rounded-lg border border-line bg-panel-2 px-4 text-sm font-medium hover:bg-panel-3">
                  <Download className="size-4" /> Download
                </a>
                <Button variant="danger" icon={<Trash2 className="size-4" />} onClick={onDelete}>Verwijderen</Button>
              </div>
            </div>
          </div>
        )}
        {gen.status === "failed" && (
          <div className="mt-3 flex flex-wrap gap-2">
            <Button icon={<RefreshCw className="size-4" />} onClick={regenerate}>Opnieuw proberen</Button>
            <Button variant="danger" icon={<Trash2 className="size-4" />} onClick={onDelete}>Verwijderen</Button>
          </div>
        )}
      </Card>
      {gen.scenes.length > 0 && (
        <Card className="p-4">
          <ScenesList scenes={gen.scenes} />
        </Card>
      )}
    </div>
  );
}

function GenerateInner() {
  const router = useRouter();
  const params = useSearchParams();
  const currentId = params.get("id");

  const [mode, setMode] = useState<"topic" | "script">("topic");
  const [topic, setTopic] = useState("");
  const [script, setScript] = useState("");
  const [styleId, setStyleId] = useState<number | "">("");
  const [orientation, setOrientation] = useState<"portrait" | "landscape">("portrait");
  const [targetSeconds, setTargetSeconds] = useState("");
  const [music, setMusic] = useState(true);
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const { data: list, mutate: refreshList } = useApi<{ generations: Generation[] }>("/api/generations", { refreshInterval: 5000 });
  const { data: styles, mutate: refreshStyles } = useApi<{ items: ReferenceStyle[] }>("/api/styles");
  const { data: current, mutate: setCurrent } = useApi<Generation>(currentId ? `/api/generations/${currentId}` : null, {
    refreshInterval: (d) => (d && (d.status === "ready" || d.status === "failed") ? 0 : 1500),
  });

  async function create() {
    setCreating(true);
    setError(null);
    try {
      const g = await api<Generation>("/api/generations", {
        method: "POST",
        json: {
          topic: mode === "topic" ? topic.trim() : undefined,
          script: mode === "script" ? script.trim() : undefined,
          reference_style_id: styleId === "" ? null : styleId,
          orientation,
          target_seconds: targetSeconds ? Number(targetSeconds) : null,
          music,
        },
      });
      router.replace(`/generate?id=${g.id}`);
      setCurrent(g, { revalidate: true });
      refreshList();
    } catch (e) {
      setError(errorText(e));
    } finally {
      setCreating(false);
    }
  }

  async function removeCurrent() {
    if (!current) return;
    try {
      await api(`/api/generations/${current.id}`, { method: "DELETE" });
      router.replace("/generate");
      refreshList();
    } catch (e) {
      setError(errorText(e));
    }
  }

  const canCreate = mode === "topic" ? topic.trim().length > 0 : script.trim().length > 0;

  return (
    <div className="space-y-6">
      <PageHeader
        title="AI Generator"
        subtitle="Genereer een video vanuit een onderwerp of eigen script, met automatisch gezocht (rechtenvrij) beeldmateriaal en optioneel een eigen stijl."
      />

      <Card className="space-y-4 p-4">
        <div className="grid grid-cols-2 gap-1 rounded-lg border border-line bg-panel-2 p-1 sm:w-96">
          <button
            type="button"
            onClick={() => setMode("topic")}
            className={cx("h-8 rounded-md text-xs font-medium transition", mode === "topic" ? "bg-panel-3 text-ink" : "text-muted hover:text-ink")}
          >
            Onderwerp (AI schrijft script)
          </button>
          <button
            type="button"
            onClick={() => setMode("script")}
            className={cx("h-8 rounded-md text-xs font-medium transition", mode === "script" ? "bg-panel-3 text-ink" : "text-muted hover:text-ink")}
          >
            Eigen script
          </button>
        </div>
        {mode === "topic" ? (
          <Field label="Onderwerp" hint="Eén zin volstaat — het model schrijft er een kort gesproken script van. Vereist een LLM-key bij Instellingen.">
            <Input value={topic} placeholder="Bijv. 3 tips om beter te slapen" onChange={(e) => setTopic(e.target.value)} />
          </Field>
        ) : (
          <Field label="Script" hint="Eén zin per regel — elke regel wordt (ongeveer) één scène met eigen beeldmateriaal.">
            <textarea
              value={script}
              onChange={(e) => setScript(e.target.value)}
              rows={5}
              placeholder={"Wist je dat...\nDaarom is het belangrijk om...\nProbeer het zelf eens."}
              className="w-full rounded-lg border border-line bg-panel-2 px-3 py-2 text-sm text-ink placeholder:text-muted outline-none transition focus:border-fire/60 focus:ring-2 focus:ring-fire/20"
            />
          </Field>
        )}
        <div className="grid gap-3 sm:grid-cols-3">
          <Field label="Stijl" hint="Optioneel — gebruikt de kleur, caption-stijl en het montagetempo van een geanalyseerde referentie.">
            <Select className="w-full" value={styleId} onChange={(e) => setStyleId(e.target.value ? Number(e.target.value) : "")}>
              <option value="">Geen stijl (standaard)</option>
              {(styles?.items ?? []).map((s) => (
                <option key={s.id} value={s.id}>{s.name}</option>
              ))}
            </Select>
          </Field>
          <Field label="Beeldformaat">
            <Select className="w-full" value={orientation} onChange={(e) => setOrientation(e.target.value as "portrait" | "landscape")}>
              <option value="portrait">Portret (9:16)</option>
              <option value="landscape">Landschap (16:9)</option>
            </Select>
          </Field>
          <Field label="Scèneduur" hint="Hoe lang elk los clipje ongeveer speelt.">
            <Select className="w-full" value={targetSeconds} onChange={(e) => setTargetSeconds(e.target.value)}>
              {DURATIONS.map(([v, label]) => (
                <option key={label} value={v}>{label}</option>
              ))}
            </Select>
          </Field>
        </div>
        <Toggle
          checked={music}
          onChange={setMusic}
          label="Achtergrondmuziek"
          hint="Uit de eigen muziekmap (zie Auto Edit) — anders alleen het eigen geluid van het beeldmateriaal. Er zit nog geen voice-over in."
        />
        {error && <div className="rounded-lg border border-warn/40 bg-warn/10 p-3 text-sm">{error}</div>}
        <Button variant="fire" className="w-full sm:w-auto" icon={<Sparkles className="size-4" />} loading={creating} disabled={!canCreate} onClick={create}>
          Genereer video
        </Button>
      </Card>

      {current && <Result gen={current} onChange={(g) => { setCurrent(g, { revalidate: true }); refreshList(); }} onDelete={removeCurrent} />}

      <Card className="space-y-3 p-4">
        <p className="flex items-center gap-2 text-sm font-semibold"><Palette className="size-4" /> Stijlprofielen</p>
        <p className="text-xs text-muted">
          Analyseer een referentievideo (alleen voor pacing, kleur en caption-stijl — nooit als bronmateriaal in de uiteindelijke video) om die stijl hierboven te kiezen.
        </p>
        {styles?.items.length ? (
          <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
            {styles.items.map((s) => (
              <StyleCard key={s.id} style={s} selected={styleId === s.id} onSelect={() => setStyleId(s.id)} />
            ))}
          </div>
        ) : (
          <p className="text-xs text-muted">Nog geen stijlprofielen.</p>
        )}
        <StyleUpload onDone={() => refreshStyles()} />
      </Card>

      <Card className="p-4">
        <p className="mb-3 text-sm font-semibold">Eerdere generaties</p>
        {list?.generations.length ? (
          <div className="grid gap-3 sm:grid-cols-3 lg:grid-cols-5">
            {list.generations.map((g) => (
              <button key={g.id} type="button" onClick={() => router.replace(`/generate?id=${g.id}`)} className="space-y-1 text-left">
                <div className="aspect-[9/16] overflow-hidden rounded-xl border border-line bg-panel-2">
                  {g.thumbnail_url ? (
                    // eslint-disable-next-line @next/next/no-img-element
                    <img src={g.thumbnail_url} alt="" className="size-full object-cover" />
                  ) : (
                    <div className="flex size-full items-center justify-center text-xs text-muted">{g.status === "failed" ? "Mislukt" : "Bezig…"}</div>
                  )}
                </div>
                <p className="truncate text-xs">{g.topic || g.script.split("\n")[0]}</p>
                <p className="text-[11px] text-muted">{relativeTime(g.created_at)}</p>
              </button>
            ))}
          </div>
        ) : (
          <EmptyState icon={<Sparkles className="size-5" />} title="Nog geen generaties" text="Vul hierboven een onderwerp of script in." />
        )}
      </Card>
    </div>
  );
}

export default function GeneratePage() {
  return (
    <Suspense fallback={<Spinner />}>
      <GenerateInner />
    </Suspense>
  );
}
