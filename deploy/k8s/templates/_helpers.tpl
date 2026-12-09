{{/* Chart-wide labels and selectors */}}
{{- define "rag.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "rag.fullname" -}}
{{- if .Values.fullnameOverride -}}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- $name := default .Chart.Name .Values.nameOverride -}}
{{- if contains $name .Release.Name -}}
{{- .Release.Name | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{- define "rag.labels" -}}
app.kubernetes.io/name: {{ include "rag.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end -}}

{{- define "rag.selectorLabels" -}}
app.kubernetes.io/name: {{ include "rag.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{/* Name of the Secret with runtime secrets: the user-managed one when
     secrets.existingSecret is set, otherwise the chart-managed one. */}}
{{- define "rag.secretName" -}}
{{- .Values.secrets.existingSecret | default (printf "%s-secrets" (include "rag.fullname" .)) -}}
{{- end -}}

{{/*
Full image reference for a built service image.
Usage: {{ include "rag.image" (dict "ctx" $ "service" "api") }}
Images come from GHCR (published by .github/workflows/publish.yml on every tag).
*/}}
{{- define "rag.image" -}}
{{- $ctx := .ctx -}}
{{- $registry := $ctx.Values.imageRegistry | default "ghcr.io/ascaronus" | trimSuffix "-" -}}
{{- printf "%s/rag-%s:%s" $registry .service ($ctx.Values.imageTag | default $ctx.Chart.AppVersion) -}}
{{- end -}}