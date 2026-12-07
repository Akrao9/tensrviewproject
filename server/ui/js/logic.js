// The page's logic that can be wrong, as pure functions: no DOM, no fetch, no clock read here (the time is passed in).
// server/tests/page/logic.test.mjs holds them; the views only draw what these return.
//
// It gives every name the page's other modules and the tests import from it. The names of the modules under logic/ are
// given from here, one module a concern, each listed after every module it imports; the names those modules share
// among themselves only are not given here.

export { ago, formatNumber, formatStep, joinWords, plural, stepText } from "./logic/words.js";
export {
  CLASS_HEADINGS, CLASS_WORDS, CLASSES, classOf, classWords, countsByClass, fieldLabel, KIND_CLASS, KIND_WORDS,
  kindWords, PROVEN_LABELS, provenLabel, recordLabel,
} from "./logic/kinds.js";
export { parseRoute, routeHash } from "./logic/routes.js";
export { storeLabel, themeButton } from "./logic/top-bar.js";
export {
  isLive, LIVE_STATES, livenessLead, rankColumns, rankMark, rankNotes, ranksSentence, STATE_WORDS, stateWords,
} from "./logic/ranks.js";
export {
  capSentence, findIncident, incidentKey, incidentKeys, incidentSentence, incidentSpan, LIVENESS_KINDS, locate,
  locationText, mergeIncidents, rankText, rerunCommand, SENTENCE_CAP, stoppedRanks,
} from "./logic/incidents.js";
export { bandDrawn, seriesFor, seriesQuery, tickLabels } from "./logic/series.js";
export {
  earlierReports, firstStepRank, hasCurrentReport, joinRanks, judgedThrough, judgeHint, readingSentence, readingWhy,
  reportsReadNote, unreportedRanks,
} from "./logic/reports.js";
export {
  niceTicks, notchLabel, notchMarks, notchWords, resumeCaption, resumeNotches, ribbonCaptionText, ribbonJudged,
  ribbonLayout,
} from "./logic/ribbon.js";
export {
  incidentsNote, judgedFact, NOT_YET_TAKEN, runStanding, serverLines, serverStateSentence, verdictLines,
  verdictSentence,
} from "./logic/verdict.js";
export { checkedParts, checkedShapes, clearStanding, groupNotChecked } from "./logic/checked.js";
export {
  captionLastKnown, freshnessWords, isLastKnownText, lastKnown, lastKnownAge, retimeLastKnown, retryDelay, troubleText,
} from "./logic/freshness.js";
export { rowView, runsCounts, runsReadNote, runsSentence, sortRuns } from "./logic/runs.js";
export { HEATMAP_CLIP, HEATMAP_SCALE, heatmapColour } from "./logic/heatmap-colour.js";
export {
  canvasPoint, HEATMAP_FEATURED, HEATMAP_ROW_PIXELS, heatmapCellAt, heatmapFeatured, heatmapGeometry, heatmapMarks,
  heatmapPaintColumns, heatmapPaintRows, heatmapRowAt, heatmapRowLabels, heatmapRows,
} from "./logic/heatmap-layout.js";
export {
  HEATMAP_EMPTY, HEATMAP_HINT, heatmapBandWords, heatmapCell, heatmapCellText, heatmapLabel, heatmapLegend,
  heatmapSummary, heatmapTitle, routerFor, routerQuery, shareText,
} from "./logic/heatmap.js";
