# Prozedurale Platzierung für beliebige Welten

Stand 2026-12-27. Schritte 0 bis 3 sind gemessen. Die Schritte 2 und 3 liegen nur in der Arbeitskopie (Branch `fernsicht`), Simons neurender ist
unverändert. Die Pfade unten meinen neurender.
Zahlen sind gerechnet (1080p, 60° Blickwinkel), wenn nicht "gemessen" dabeisteht.

## Ziel

- Milliarden Objekte auf 200x200 km (etwa die größte natürliche Sichtweite), ohne Position, Drehung oder Größe pro Objekt zu speichern.
- Zoomen und Annähern ändern nichts am Inhalt des Bildes, es wird nur feiner.
- Zwei Spieler sehen dieselbe Welt.
- Nicht nur Wald: Ein anderer Entwickler beschreibt seine Welt selbst, ob Sci-Fi, Wüste oder Fantasie, ohne den
  Renderer zu ändern und ohne ein Netz zu trainieren.

## Entscheidungen

| Entscheidung | Stand |
|---|---|
| Objekte entstehen aus Seed und Regeln, gespeichert wird nur das Rezept | entschieden |
| A: Jedes Objekt ab einem Pixel Breite wird einzeln gezeichnet, ohne Ausdünnen | gebaut und gemessen, bleibt der Standard. Die Grenze ist eine Einstellung der Grafikstufen (1, 2 oder 3 Pixel) |
| C: Darunter zählt es in die Summe seines Bodenfelds | für die Wiese gebaut und gemessen |
| Regeln sind allgemein und kommen vom Nutzer | entschieden |
| Welt-Seed, Entscheidungen in Ganzzahlen, gleiche Rechnung in Go, Liste der Änderungen | entschieden |
| Weltgröße 200x200 km | entschieden |
| Auch gespeicherte Bäume in der Ferne nicht mehr ausdünnen, sondern summieren | Ziel, nach der Wiese |
| Kein Regelnetz | Vorschlag, Begründung unten |

## Befund heute

- Der Bewuchs (`core/raster/growth.go`) entsteht schon aus Hash und Karte. Seit der Umstellung (Branch `einheit`)
  schreibt er normale Instanzen für den Frame und wird von den Kernels der Bäume gezeichnet.
- Er dünnt nach Entfernung, Zoom und Blickwinkel aus. In 50 m bleibt auf ebener Wiese aus Augenhöhe etwa jedes 60.
  Büschel, an einem zugewandten Hang etwa jedes 3., mit 10-fachem Zoom fast jedes.
- Er ist auf eine Wiese zugeschnitten: höchstens 8 Pflanzen, 3 Abstände, 5 Regeln pro Quadrat, 2 m Höhe, 0,3 m Überstand,
  dazu Felder wie `Clumps` und `Waves`.
- Es gibt keinen Welt-Seed, die Entscheidungen fallen in float32, und die Kollision kennt den Bewuchs nicht.

## Aufbau

Der Renderer kennt vier Begriffe und keinen davon als "Gras" oder "Baum".

1. **Schicht**: eine Sorte Objekte mit eigenem Raster, zum Beispiel Stämme alle 8 m oder Blätter alle 15 cm.
2. **Ort**: worauf die Schicht steht.
3. **Regel**: wie wahrscheinlich auf einem Platz etwas steht und wie groß es ist.
4. **Asset**: was dort steht, jedes einmal im Speicher.

### Orte

| Ort | Raster | Beispiele |
|---|---|---|
| Land | Quadrate auf dem Höhenfeld | Bäume, Gras, Kristalle, Trümmer |
| Oberfläche einer anderen Schicht | feste Punkte, einmal pro Asset | Moos auf Stämmen, Kabel und Lampen an Wänden |
| Raum | Würfel | Asteroiden, schwebende Inseln |
| Linie | Abschnitte | Zäune, Rohre, Laternen |

Zuerst Land und Oberfläche. Raum und Linie folgen, wenn eine Welt sie braucht; die Schnittstelle lässt Platz dafür.

Grenze: Das Land selbst ist heute ein Höhenfeld. Höhlen und Raumstationen gehen als Assets mit Dingen auf ihrer Oberfläche,
runde Planeten gehen damit noch nicht.

### Regeln

Eine Regel ist ein kurzer Ausdruck, den der Nutzer in Go zusammensetzt. Er wird in ein kleines Programm aus
Ganzzahl-Schritten übersetzt, das Go und Kernel gleich ausführen.

- Eingaben: Höhe, Hang, Ausrichtung, eigene Karten, Rauschen, Zufallszahl des Platzes, Nähe zu einer früheren Schicht.
  Auf Oberflächen dazu: wohin die Stelle nach der Drehung zeigt.
- Rechnen: plus, minus, mal, kleiner, größer, mischen, weiche Stufe, begrenzen.
- Feste Zahl von Schritten (Vorschlag 32), keine Schleifen: Die Kosten sind begrenzt, und ein Programm von außen kann die
  Karte nicht aufhängen.
- `Chance` ist weich und wird pro grobem Feld gerechnet und gemerkt. `Never` ist hart, wird am genauen Ort jedes Objekts
  geprüft und hat immer Vorrang.

Wem das nicht reicht, der füllt seine Karten beim Laden mit beliebigem Go-Code oder stellt Objekte einzeln hin wie bisher.

### Skizze der API

Namen vorläufig.

```go
w.Scatter = scatter.World{
	Seed: 42,
	Maps: maps, // eigene Karten: Feuchtigkeit, Strahlung, Verschmutzung, was die Welt braucht
	Layers: []scatter.Layer{
		{Name: "stamm", On: scatter.Land(8), Kinds: trunks, Chance: scatter.Map("wald"),
			Never: scatter.Above(scatter.Map("wasser"), 0), Size: scatter.Between(0.7, 1.3)},
		{Name: "laub", On: scatter.Land(0.15), Kinds: leaves, Chance: scatter.Near("stamm", 6)},
		{Name: "moos", On: scatter.Surface("stamm"), Kinds: moss, Chance: scatter.Mul(scatter.Up(), scatter.Map("feucht"))},
	},
}
```

Dieselben Bausteine für eine Sci-Fi-Welt:

```go
{Name: "wand", On: scatter.Land(6), Kinds: panels, Chance: scatter.Map("station")},
{Name: "kabel", On: scatter.Surface("wand"), Kinds: cables, Chance: scatter.Noise(3)},
{Name: "kristall", On: scatter.Land(2), Kinds: crystals, Chance: scatter.Mul(scatter.Slope(20, 40), scatter.Map("strahlung"))},
```

### Reihenfolge und Zufall

- Schlüssel eines Objekts: Welt-Seed, Schicht, Platz. Auf Oberflächen kommt der Schlüssel des Trägers dazu, darum trägt
  jeder Stamm andere Blätter.
- Eine Schicht darf nur frühere Schichten fragen und nur so weit, wie deren Raster reicht. So sind höchstens 3x3
  Plätze zu prüfen, und es entsteht kein Kreis.
- Wie weit ein Objekt über seinen Platz ragt, folgt aus dem Kasten des Assets mal der größten Größe, statt aus festen 0,3 m.
- Höhen werden durch Malnehmen mit einer Zweierpotenz und Abrunden zu Ganzzahlen, das ist auf jedem Gerät exakt.

### Änderungen

Eine Tabelle vom Schlüssel zu "weg". Bewegte Objekte sind im Rezept "weg" und stehen als gewöhnliche Instanz woanders.
Einzelbilder, Summen und Kollision lesen dieselbe Tabelle.

## Die Ferne

### A: einzeln ab einem Pixel

Ein 4,6 cm breiter Platz ist bis etwa 77 m mindestens einen Pixel breit. Auf ebener Fläche liegen bis dahin höchstens
1,5 Mio. Büschel im Bild, Platz ist für 8,4 Mio. pro Frame. Die Grenze gilt je Schicht: ein Blatt wechselt nach Metern, ein
10 m breiter Baum nach etwa 16 km.

### C: echte Summen

- Ein Feld ist etwa einen Pixel groß, bei flachem Blick entsprechend größer. So bleibt ihre Zahl in der Größenordnung
  der Pixel, höchstens etwa 2 Mio. Beim Ausdünnen war der Blickwinkel ein Fehler, hier nicht: Eine Summe verliert keine
  Objekte.
- Das Feld geht die Plätze durch, die in ihm liegen, und fragt dieselbe Entscheidung wie A. Es summiert die mittlere
  Farbe, Höhe, Dichte, Ausrichtung und den Lichtdurchlass der Assets, die dort wirklich stehen.
- Ab etwa 256 Plätzen genügt die Wahrscheinlichkeit aus der Regel: Die Abweichung ist dann rund 1/16 der eines einzelnen
  Platzes.
- Speicher: 16 Byte pro Feld, mit Zwischenspeicher etwa 65 MB. Im heutigen Brick-Format wären es rund 290 MB, darum ein
  eigenes kompaktes Format. Gezeichnet wird es mit denselben Funktionen wie jede andere Zelle.
- Alle Felder eines Bildes entstehen im selben Frame. Der Zwischenspeicher macht es schneller, nie anders.

### Übergang

Jedes Objekt steckt immer an genau einer Stelle, einzeln oder in der Summe. Um die Ein-Pixel-Grenze entscheidet ein Los
aus seinem Schlüssel, wann es wechselt, damit kein Ring entsteht. Beide Seiten brauchen dieselbe mittlere Helligkeit.

### 200x200 km

- Pro Objekt wird nichts gespeichert, die Fläche ändert dort nichts. Höhen und Karten wären bei 4 m Raster rund 50 GB, sie
  werden deshalb mit der Entfernung gröber, wie die gestreamten Geländestufen heute.
- Die Summen müssen auch mit gröberen Karten dieselbe Helligkeit und Struktur ergeben. Das ist ein eigener Prüfpunkt.
- Gestreamte Welten behalten heute ab etwa 20 km nur einen Teil der Bäume und zeichnen ihn größer (`World.Thin`). Das soll
  durch Summen ersetzt werden.

## Warum kein Regelnetz

Ein Netz kennt nur Regeln, die seinen Trainingsdaten ähneln. Eine fremde Welt mit eigenen Karten müsste es erraten. Das kleine
Regelprogramm tut genau, was der Entwickler schreibt, ist bitgleich und braucht kein Training. Die Karten entstehen ohnehin
einmal beim Laden, dort spart ein Netz nichts. Phase 3 des Auftrags entfällt nach diesem Vorschlag.

## Schritte

Jeder Schritt läuft in einer Arbeitskopie und endet mit Messwerten und einem Halt.

| Schritt | Inhalt | Weiter, wenn |
|---|---|---|
| 0 (fertig) | Grundlage: offene Kartentests und Zeiten der Gras-Umstellung | Tests grün |
| 1 (fertig) | Zoomprobe bauen, heutigen Stand messen | Zahlen liegen vor |
| 2 (gemessen) | A: nicht mehr ausdünnen bis ein Pixel | Zeit und Bild vertretbar |
| 3 (gemessen) | C: Summen für die Wiese, Übergang, Grenze als Einstellung | Zoomprobe besteht |
| 4 | Allgemeine Schichten und Regeln, Seed, Ganzzahlen, Go-Zwilling, Änderungen; `Growth` entfällt | Go und Kernel bitgleich |
| 5 | Oberflächen: Laub und Moos auf Stämmen, ihre Summe färbt die Rinde | Waldboden besteht Zoomprobe |
| 6 | Kleine Sci-Fi-Welt nur über die API | keine Zeile in `core/` oder den Kernels dafür geändert |

In Schritt 3 wird "Was steht auf diesem Platz?" eine einzige Funktion, die A und C benutzen. Schritt 4 tauscht dann nur sie aus.

Den Vergleich mit gespeicherten Instanzen (1 Mio., 10 Mio., Maximum) gibt es in Schritt 2 mit. Das Maximum setzt eine
Konstante im Renderer, rund 29 Mio., nicht der VRAM.

### Messungen

- **Zoomprobe**: Bild mit 10-fachem Zoom, auf ein Zehntel verkleinert, gegen denselben Ausschnitt der normalen Ansicht.
  Vorschlag: mittlere Helligkeit höchstens 1 % verschieden, Fehler nicht größer als bei den heutigen Bäumen.
- **Fahrt und Zoomfahrt**: Änderung von Bild zu Bild, damit Flimmern und Ringe auffallen.
- **Zoomsprung**: Zeit des ersten Bildes danach, der schlechteste Fall für C.
- **Zeit** pro Frame und Kernel, **VRAM**. Vorschlag: höchstens 2 ms mehr als heute.
- **Gleichheit**: feste Seeds, Go gegen Kernel, alle Plätze eines Testgebiets.

## Messwerte vom 2026-12-26: heutiger Stand

RX 9070 XT, 1920x1080, Beispielwelt, Branch `einheit` mit den Kernels aus Simons Ordner. Alles gemessen.

**Kartentests:** 62 von 62 grün, kein Absturzbericht des Treibers.

**Zoomprobe** (`cmd/mess -zoom 2,10`, noch in der Arbeitskopie): so viel heller oder dunkler ist die normale Ansicht als
dieselbe Stelle durch das Glas. Spanne über die Blickpunkte, in denen genug Pixel der Art liegen, ohne den liegenden:

| Was | gegen 2-fach | gegen 10-fach |
|---|---|---|
| Wiese unter 10 m | -5 bis -12 % | nicht im Bild |
| Wiese 10 bis 40 m | -10 bis -29 % | -22 bis -51 % |
| Wiese 40 bis 150 m | -1 bis -6 % | -41 bis -51 % |
| Wiese 150 bis 600 m | -7 bis +7 % | -22 % (ein Blickpunkt) |
| Bäume, Häuser und ihre Schatten | -4 bis +6 % | -8 % (ein Blickpunkt) |

Liegend, mit den Halmen direkt vor dem Auge, weicht die Wiese gegen 10-fach unter 1 % ab.

![Links durch das 10-fache Glas gesehen und verkleinert, rechts dieselbe Stelle ohne Glas](zoomvergleich-10x.png)

Ohne Glas stehen einzelne Büschel vor dunklen Lücken, mit Glas ist die Wiese dicht. Das passt zum Ausdünnen; ob das Licht der
Büschel mitwirkt, ist nicht getrennt gemessen. Schritt 2 zeigt es.

**Zeit** (Median, "erstes" ist das erste Bild nach dem Sprung an den Ort):

| Blickpunkt | ms pro Bild | erstes Bild |
|---|---|---|
| Hauptblick | 29,5 | 750 (Programmstart) |
| Seite / links / flach | 26,5 / 29,0 / 26,4 | 34 / 35 / 40 |
| hinten / 12 m hoch | 20,7 / 15,1 | 24 / 43 |
| Hauptblick, 10-fach | 31,2 | 46 |
| Seite, 10-fach | 57,5 | 229 |
| hinten, 10-fach | 85,2 | 347 |
| liegend | 58,5 | 141 |
| liegend, 10-fach | 235 | 1093 |

- Das meiste geht in `point_draw`, liegend in `near`. Das Aufstellen der Büschel kostet unter 1 ms.
- Liegend mit 10-fach waren 52 der Bilder nicht gleich dem ersten. Das darf nicht sein; Ursache offen.
- **VRAM:** höchstens 13,1 GB belegt, davon 0,8 GB schon vorher.

Folge für den Plan: Die Zeit hängt an den Zellen pro Büschel, nicht an der Zahl der Büschel. A braucht darum gröbere Stufen für
Büschel, die nur wenige Pixel groß sind, und "höchstens 1 %" ist strenger, als die Bäume heute sind.

## Messwerte vom 2026-12-27: Schritt 2 (A)

Gleiche Karte, Welt und Blickpunkte. Ein Büschel fällt erst weg, wenn sein Platz schmaler als ein Pixel ist; bis zu einem halben
Pixel nimmt das weich zu, darunter bleibt das alte Ausdünnen, bis C es ersetzt. Außerdem teilt jetzt die Karte statt der CPU die
Bodenquadrate fein auf; die CPU brauchte dafür rund 3,5 ms, der Hauptblick fiel damit von 51,7 auf 48,9 ms. Kartentests 62 von 62, Unit-Tests, vet (Windows und
Linux) und Testregeln grün.

**Zoomprobe** (so viel heller oder dunkler ist die normale Ansicht als das Glas; sechs Blickpunkte):

| Was | 2-fach vorher | 2-fach jetzt | 10-fach vorher | 10-fach jetzt |
|---|---|---|---|---|
| Wiese 10 bis 40 m | -10 bis -29 % | -1 bis +11 % | -22 bis -51 % | +1 bis +15 % |
| Wiese 40 bis 150 m | -1 bis -6 % | -4 bis -9 % | -41 bis -51 % | -1 bis +16 % |
| Wiese 150 bis 600 m | -7 bis +7 % | -1 bis -34 % | -22 % | nicht im Bild |

Bis etwa 80 m hält A, was es soll. Dahinter ist die Wiese dunkler als durch das Glas, weil dort noch ausgedünnt wird. "Höchstens
1 %" ist nicht erreicht.

**Zeit** (ms pro Bild, Median):

| Blickpunkt | vorher | A ab 1 Pixel | ab 2 Pixeln | ab 3 Pixeln | Büschel vor A / A |
|---|---|---|---|---|---|
| Hauptblick | 29,5 | 48,9 | 40,0 | 36,5 | 0,2-0,4 Mio. / 1,9 Mio. |
| Seite | 26,5 | 44,4 | 34,6 | 30,7 | / 2,3 Mio. |
| 12 m hoch | 15,1 | 32,5 | 20,4 | 14,9 | / 2,2 Mio. |
| links / flach / hinten | 29,0 / 26,4 / 20,7 | 49,9 / 44,3 / 39,9 | | | / 1,9-2,2 Mio. |
| Hauptblick / Seite, 10-fach | 31,2 / 57,5 | 31,0 / 56,3 | | | |

Die Spalten "ab 2" und "ab 3 Pixeln" haben noch keine Summen dahinter. Was C kostet, kommt dazu und ist nicht gemessen.

**Verworfen:** Zellen kleiner Büschel doppelt so breit zeichnen. Es spart in Hauptblick und Seite 7 bis 8 ms, in 12 m Höhe nichts,
macht die Wiese in 10 bis 40 m aber 9 % (gegen 10-fach 13 bis 22 %) zu hell.

**Fahrt und Zoomfahrt** (`cmd/mess -ride 60`: in 60 Schritten auf 10-fach, dann 60-mal 2 cm vorwärts):

| | vorher | A |
|---|---|---|
| Zoomfahrt, Helligkeit der Mitte insgesamt | +27 bis +102 % | -1 bis -16 % |
| Zoomfahrt, größter Sprung in einem Schritt | 2,2 bis 3,3 % | 1,3 bis 10,3 % |
| vorwärts, Änderung je Bildquadrat und Schritt | 0,23 bis 0,68 % | 0,22 bis 0,62 % |

**Fehler, der bleibt:** Zwischen 3,8- und 4,8-fachem Zoom braucht das Bild bis zu 9,3 Mio. Büschel, die Liste fasst 8,4 Mio. Dann
fehlt ein Teil, die Helligkeit springt um 8 bis 10 %, und Bilder desselben Blicks sind nicht mehr gleich. Bei 2,5- bis 5-fachem
Zoom kostet ein Bild 90 bis 146 ms (beides am Blickpunkt Seite gemessen). Eine längere Liste würde den Sprung beheben, nicht die Zeit. Ab zwei Pixeln wäre es etwa ein
Viertel der Büschel (gerechnet) und passt.

**Gespeicherte Instanzen** (Wiese aus Einzelobjekten um das Auge, gleicher Abstand von 4,6 cm, überall ohne Regel gesetzt, darum
dichter als die echte):

| Instanzen | reicht vom Auge | Hauptblick | 12 m hoch | VRAM dazu |
|---|---|---|---|---|
| 0 | | 13,4 ms | 10,7 ms | |
| 1 Mio. | 23 m | 53,8 ms | 13,6 ms | 0,1 GB |
| 3 Mio. | 40 m | 60,1 ms | 28,4 ms | 0,2 GB |
| 10 Mio. | 73 m | 71,6 ms | 46,3 ms | 0,7 GB |
| 25 Mio. | 115 m | 86,5 ms | 70,8 ms | 1,6 GB |

Weiter als 25 Mio. (Grenze rund 29 Mio.) wurde nicht gemessen. Dieselbe Dichte auf 200x200 km wären rund 19 Billionen Plätze, bei
etwa 70 Byte also über 1 Mio. GB. Speichern scheidet aus. Teuer ist das Zeichnen, nicht das Erzeugen: Das Aufstellen der Büschel
kostet bei A unter 2 ms.

**Offen:** Im Liegen sind Bilder desselben Blicks nicht gleich. Das war vor Schritt 2 schon so.

**Entscheidung (Simon):** Es bleibt bei einem Pixel, optimiert wird dort.

## Messwerte vom 2026-12-27: Verdecktes aussortieren

**Gezählt** im fertigen Bild (A ab einem Pixel):

| Blickpunkt | Büschel aufgestellt | davon zu sehen | in ganz unsichtbaren Quadraten (0,74 m) |
|---|---|---|---|
| Hauptblick | 1,93 Mio. | 8,8 % | 33 % |
| Seite | 2,28 Mio. | 9,3 % | 37 % |
| 12 m hoch | 2,21 Mio. | 31,4 % | 4 % |

**Verworfen: nahe Büschel zuerst zeichnen und verdeckte Quadrate dahinter weglassen.** Die Zahl der Büschel sinkt nur um höchstens 1 %. Gras ist
voller Lücken, und das Tiefenbild merkt sich je Block den fernsten Punkt, also fast immer eine Lücke. Jedes Büschel gegen die
einzelnen Bildpunkte zu prüfen lässt 1 bis 7 % weg und kostet 1 bis 3 ms mehr, als es spart. Die meisten Büschel sind unsichtbar, aber
kaum eines ist nachweisbar verdeckt, bevor es gezeichnet ist.

**Eingebaut: größere Merktabelle.** Der Renderer merkt sich, welche Zellblöcke im letzten Bild zu sehen waren. Die Tabelle hatte 4,2 Mio.
Plätze für bis zu 9,6 Mio. Blöcke; teilen sich mehrere einen Platz, wird auch der verdeckte gezeichnet. Mit 16,8 Mio. Plätzen
(48 MB VRAM mehr je Ansicht) sinken die gezeichneten Blöcke im Hauptblick von 9,8 auf 7,1 Mio. Alle sechs Bilder sind bitgleich.

| ms pro Bild | vor A | A | A mit größerer Tabelle | vor A mit größerer Tabelle |
|---|---|---|---|---|
| Hauptblick | 29,5 | 49,4 | 41,7 | 27,8 |
| Seite | 26,5 | 44,9 | 38,9 | 25,1 |
| 12 m hoch | 15,1 | 32,8 | 30,4 | 15,1 |
| links | 29,0 | 50,2 | 42,5 | |
| flach | 26,4 | 44,7 | 37,9 | |
| hinten | 20,7 | 40,3 | 35,6 | |

Kartentests 62 von 62, Unit-Tests, vet und Testregeln grün. Der Zoomfehler (über 8,4 Mio. Büschel bei etwa 3,8- bis 4,8-fach) ist
geblieben, der größte Sprung ist weiter 10,3 %.

**Wo die Zeit jetzt steckt:** Von den noch gezeichneten Blöcken im Hauptblick (7,1 Mio.) lässt das fertige Bild selbst mit genauer
Prüfung 5,8 Mio. offen. Aussortieren bringt also nur noch wenig. Zu holen ist mehr bei den Blöcken pro nahem Büschel und bei den
Büscheln, die nur ein oder zwei Bildpunkte beitragen (rund 40 % der sichtbaren).

## Messwerte vom 2026-12-27: Schritt 3 (C)

**So arbeitet es:** Jedes Büschel ist einzeln da, solange sein Platz einen Pixel breit ist. Von dort bis zu einem halben Pixel mehr
wechselt es nach seinem Los in die Summe seines Feldes. Das alte Ausdünnen ist entfallen. Ein neuer Kernel
(`raster_grow_far_kernel`) verfolgt je Pixel den Blickstrahl durch die Pflanzenschicht und liest dabei Felder von etwa Pixelbreite oder
gröber: mittlere Farbe, Lichtdurchlass, Glanz, Höhe und Dichte in vier Höhenstufen. So behält ferne Wiese ihre Höhe und verdeckt die
Füße von Häusern und Fässern. Einzelbüschel und Summe fragen dieselbe Funktion, was auf einem Platz steht (`xg_plant_of`). Wie breit
und hoch eine Pflanze deckt, wird beim Start aus ihren Zellen gemessen. Aus großen Feldern werden 16 ausgeloste Plätze gelesen, nicht
wie geplant die Wahrscheinlichkeit der Regel.

**Einstellung:** `GrowCoarse` in Kamera und View, im Beispiel `plant_pixels` und der Menüpunkt "Distant grass". Vorbelegt sind Ultra und
High mit 1 Pixel, Medium mit 2, Low mit 3 (Vorschlag).

**Zoomprobe gegen 2-fach** (normale Ansicht heller oder dunkler als das Glas, nur Wiese):

| Blickpunkt | 150 bis 600 m, nur A | 150 bis 600 m, A und C | 40 bis 150 m, A und C |
|---|---|---|---|
| Hauptblick | -17,8 % | -2,1 % | -3,8 % |
| Seite | -25,2 % | -1,7 % | -6,5 % |
| hinten | -24,8 % | -1,5 % | -4,6 % |
| 12 m hoch | -33,6 % | +2,2 % | -1,6 % |
| links | -0,5 % | -0,8 % | -8,2 % |

Jenseits von 600 m sind es -1,8 bis +1,1 %. Gegen 10-fach bleiben unter 40 m bis +15 %, in 12 m Höhe +16 %: Das liegt an den einzeln
gezeichneten Büscheln und war vor C schon so. "Höchstens 1 %" ist also nicht erreicht.

**Zeit** (ms pro Bild, Median; in Klammern der neue Kernel):

| Blickpunkt | nur A | A und C, 1 Pixel | 2 Pixel | 3 Pixel |
|---|---|---|---|---|
| Hauptblick | 41,7 | 42,3 (1,5) | 35,4 (1,3) | 33,1 (1,2) |
| Seite | 38,9 | 40,0 (1,2) | 33,5 (2,4) | 31,5 (2,3) |
| 12 m hoch | 30,4 | 30,1 (1,5) | 20,9 (3,1) | 15,5 (3,1) |
| links | 42,5 | 42,5 (1,5) | 35,2 (1,3) | 31,9 (1,1) |
| flach | 37,9 | 38,5 (1,3) | | |
| hinten | 35,6 | 36,1 (1,1) | | |

- Bei einem Pixel macht C nichts schneller, weil dort gleich viele Büschel stehen wie vorher (1,9 bis 2,2 Mio.). Bei 2 Pixeln sind es 0,4
  bis 0,55 Mio., bei 3 Pixeln 0,1 bis 0,25 Mio.
- Erstes Bild nach einem Sprung: 39 bis 119 ms.
- **VRAM:** 64 MB mehr für die Felder (gerechnet).
- Bilder desselben Blicks sind an allen sechs Blickpunkten gleich.

**Fahrt und Zoomfahrt:** vorwärts ändert sich je Schritt so viel wie mit A allein (0,21 bis 0,62 %). Der Überlauf bei 3,8- bis 4,8-fachem
Zoom (Blickpunkt Seite) bleibt bei einem Pixel: größter Sprung 9,9 %, langsamstes Bild 296 ms. Bei 2 Pixeln ist er weg: größter Sprung
0,7 %, langsamstes Bild noch 275 ms.

**Was man sieht:** Mit einem Pixel ist kein Übergang zu erkennen, und die dunklen Sprenkel in der Ferne sind weg. Mit 2 und 3 Pixeln bleibt die
Helligkeit im Hauptblick gleich, aus 12 m Höhe wird das Bild bei 3 Pixeln bis 9 % heller. Die Wiese wirkt dort glatt, stellenweise sieht
man die Felder als Flecken.

**Prüfungen:** Kartentests 62 von 62, Unit-Tests und vet (Windows, Linux) grün. Ein neuer Kartentest vergleicht Summen mit einzeln
gezeichneten Halmen, von oben und gegen den Horizont.

**Offen:** der Überlauf bei einem Pixel (behoben, siehe unten); Struktur in den Summen für 2 und 3 Pixel; gespeicherte Bäume in der Ferne.

## Messwerte vom 2026-12-27: Sprung beim Zoomen behoben

**Ursache:** Zwischen 4- und 6-fachem Zoom braucht ein Bild an drei Blickpunkten (Seite, hinten, flach) bis zu 9,6 Mio. Büschel, die Liste fasste
8,4 Mio. Dazu wurde ein Bild verworfen und neu gezeichnet, sobald eine Liste nicht reichte, bis zu dreimal hintereinander.

**Verworfen: Verdecktes weglassen.** Selbst gegen das fertige Bild geprüft, bleiben am Blickpunkt Seite bei 4-fachem Zoom rund 80 % der Büschel
übrig.

**Eingebaut:**

- Platz für 33,5 Mio. Büschel statt 8,4 Mio., belegt nur bei Bedarf (32 Byte je Büschel, voll rund 1 GB). Dafür ist die Blocktabelle
  doppelt so groß. Die Obergrenze für gespeicherte Instanzen steigt dadurch rechnerisch von 29 auf 50 Mio.; über 25 Mio. ist nicht gemessen.
- Listen wachsen schon bei drei Vierteln Füllung, und zwar aufs Doppelte des Bedarfs. Beim stufenweisen Zoomen wird kein Bild mehr
  verworfen, bei einem plötzlichen großen Sprung kann es noch vorkommen.

| Zoomfahrt auf 10-fach, 1 Pixel | größter Sprung vorher | jetzt | langsamstes Bild vorher | jetzt |
|---|---|---|---|---|
| Seite | 9,9 % | 0,7 % | 214 bis 296 ms | 106 ms |
| hinten | 4,4 % | 0,6 % | 114 ms | 129 ms |
| flach | 4,6 % | 0,3 % | 99 ms | 96 ms |

- Ohne Zoom sind alle sechs Bilder bitgleich und gleich schnell (30 bis 43 ms).
- **VRAM:** Spitze nach Zoomfahrten an Seite und hinten 14,5 statt 13,9 GB, nach allen sechs Blickpunkten 14,8 GB (davon 0,85 GB
  schon vorher belegt).
- Kartentests 62 von 62, Unit-Tests und vet grün.

**Bleibt:** Bei 3- bis 9-fachem Zoom kostet ein Bild an diesen drei Blickpunkten 70 bis 120 ms, weil dort wirklich so viele Büschel einen Pixel
breit sind. Auf einer endlosen Ebene ohne Hügel wächst ihre Zahl mit dem Zoom weiter, die neue Grenze läge gerechnet bei etwa 14-fach.

## Vorschlag vom 2026-12-27: Optimierung vor Schritt 4 (O1 und O2 als Versuch gebaut, O3 bis O5 nicht freigegeben)

**Gemessen** (1080p, 1 Pixel, Hauptblick / Seite / 12 m hoch):

- Zeichnen der Zellen mit Vorprüfung 29 / 27 / 19 ms von 42 / 40 / 30 ms. Auswählen und Aufstellen zusammen etwa 2 ms.
- 97 bis 98 % der gezeichneten Blöcke sind Bewuchs (12 m hoch 94 %), der Rest die 1,7 Mio. gespeicherten Objekte.
- 53 / 51 / 54 % der gezeichneten Zellen gehören zu Objekten, von denen kein Bildpunkt zu sehen ist, im Hauptblick zwischen 20 und 160 m 80 %.
- Renderer rund 11,6 GB, davon Modelle 9,7 GB: Blöcke 6,9 GB, Feinformen 2,7 GB. Acht Felsen allein 4,2 GB.
- Ein Block speichert 729 Eckpunkte, benutzt werden im Mittel 171.
- Ein Bild zeichnet aus 158 bis 392 MB verschiedener Blöcke (ohne Feinformen).

**Vorgeschlagene Schritte**, je mit Messung und Halt:

| | Inhalt | Erwartung (geschätzt) |
|---|---|---|
| O1 | Sichttiefe je Bodenquadrat aus den Summen, von großen zu kleinen Quadraten; was darunter liegt, wird nicht aufgestellt, Lücken füllt die Summe | Hauptblick 42 auf etwa 30 ms |
| O2 | Blöcke ohne ungenutzte Eckpunkte speichern, verlustfrei | Modelle 9,7 auf etwa 4,5 GB |
| O3 | Feinste Stufen nur laden, wo sie gebraucht werden | Renderer insgesamt etwa 3 bis 4 GB |
| O4 | Bewuchs unter 10 m und die übrigen rund 13 ms des Bildes | offen |
| O5 | Blütenfarbe eigens in der Summe, Prüfung mit einer Blumenwiese | Farbe aus der Ferne wie aus der Nähe |

### O1, gebaut und gemessen am 2026-12-27 (Arbeitskopie, nicht übertragen)

Eine Pflanze wird nicht aufgestellt, wenn die Pflanzen davor von ihr im Mittel weniger als einen halben Abtastpunkt übrig lassen (ein Pixel
hat vier). Wie viel davor steht, kommt aus den Summen von C, gerechnet je Quadrat von 16 x 16 Plätzen an vier Orten und acht Höhen. Wie viel die
Pflanze bedeckt, kommt aus ihrer wirklichen Fläche. Die Regel gilt für jede Pflanze jeder Welt. Von großen zu kleinen Quadraten wurde
nicht zusätzlich ausgesondert: Die ganze Auswahl kostet nur 2 bis 3 ms.

| 1080p, 1 Pixel | vorher ms | mit O1 ms | Büschel mit O1 | Helligkeit |
|---|---|---|---|---|
| Hauptblick | 42,3 | 32,8 | 205 000 | -0,4 % |
| Seite | 40,0 | 31,3 | 232 000 | -0,3 % |
| 12 m hoch | 30,1 | 26,2 | 1 057 000 | -0,2 % |
| links | 42,6 | 32,7 | 234 000 | -0,2 % |
| flach | 38,6 | 30,0 | 205 000 | -0,4 % |
| hinten | 36,2 | 27,1 | 213 000 | -0,1 % |

Vorher waren es 1,86 bis 2,19 Mio. Büschel.

- Zoomvergleich 2x und 10x (Hauptblick, Seite): je Entfernung höchstens 1 Prozentpunkt anders als vorher.
- Fahrt und stufenloser Zoom: größte Helligkeitsänderung je Schritt höchstens 0,13 Prozentpunkte höher (flach 0,29 auf 0,42 %), geradeaus gleich.
  Langsamstes Bild 52 bis 71 statt 58 bis 129 ms.
- 16 MB mehr Grafikspeicher für eigene Summen der Prüfung. Teilt sie sich die Tabelle mit dem Bild oder ist die Tabelle zu klein, verdrängen
  sich die Felder in jedem Bild, und die Prüfung kostet 10 bis 40 ms.
- Verworfen: feste Grenze nach Restlicht (nahes Gras wird sichtbar dünner, -1,5 %), Bedeckung pauschal aus der Größe (dichte Blätter fallen zu früh weg).
- Grenze: Es ist eine Schätzung aus der Dichte. Vereinzelt fehlt in einer Lücke ein Halm. Stadt und liegende Sicht sind nicht eigens gemessen.
- 62 von 62 Kartentests bestanden, darunter ein neuer für das Weglassen.

Es bleiben 5,3 von 7,1 Mio. Blöcken im Hauptblick, vor allem Bewuchs unter 10 m (O4).
**Empfehlung:** O1 behalten, als Nächstes O2.

### O2, gebaut und gemessen am 2026-12-27 (Arbeitskopie, nicht übertragen)

Die Modelldateien und der Speicher des Rechners bleiben, wie sie sind; gepackt wird beim Hochladen (`core/raster/pack.go`). Von den
729 Eckpunkten eines Blocks liegen im Mittel 172 um gefüllte Zellen. Die Materialwerte der übrigen sind Auffüllung und wiederholen zu
94 % bitgenau den nächsten Eckpunkt der nächstgröberen Stufe. Gespeichert werden die 172 und jeder Wert, den die gröbere Stufe nicht genau
so liefert, zusammen im Mittel 214 je Block. Alles andere liest der Kernel in der gröberen Stufe nach.

| | vorher (O1) | mit O2 |
|---|---|---|
| Modelle auf der Karte (dezimale GB) | 10,2 GB | 5,2 GB |
| belegter Grafikspeicher insgesamt, Hauptblick und Seite (Windows, mit rund 0,8 GB für den Rest des Rechners) | 13,0 GB | 8,3 GB |
| Hauptblick / Seite | 32,8 / 31,4 ms | 33,0 / 31,5 ms |

- Verlustfrei: Je Blickrichtung weichen von 2 Mio. Pixeln höchstens 11 ab (Rundung beim Rechnen, die Daten sind bitgleich).
- Fahrt und stufenloser Zoom: Helligkeit wie mit O1, langsamstes Bild höchstens 1,4 ms anders.
- Der Start dauert rund 3 s länger (Packen, bisher nacheinander gerechnet).
- Die Speichergrenze der Voreinstellungen (3 und 4 GB) zählt jetzt die gepackte Größe. Bei gleicher Grenze bleibt also mehr Feinheit erhalten.
- Verworfen: Auffüllwerte ganz weglassen und die gröbere Stufe weich lesen, 10 % der Pixel weichen dann leicht ab.
- 63 von 63 Kartentests bestanden, darunter ein neuer für das Nachlesen in der gröberen Stufe.

Von den 5,2 GB sind 2,9 GB Feinformen und 2,3 GB Blöcke. **Empfehlung:** O2 behalten, als Nächstes O4 für mehr fps; O3 danach.

## Risiken

- A zeichnet viel mehr Büschel als heute. Kostet es zu viel, wechselt ein Objekt früher in die Summe, zum Beispiel bei zwei
  Pixeln, und nie zurück zum Ausdünnen.
- Eine Summe zeigt das Mittel. Glanz und Schatten zwischen den Objekten müssen darin stecken, sonst wirkt die Ferne flach.
- Schatten- und Spiegelstrahlen treffen erzeugte Objekte nicht. Für kleine reicht eine Näherung, für erzeugte Bäume nicht:
  Große Objekte bleiben deshalb gespeicherte Instanzen, bis das gelöst ist.
- Assets belegen heute rund 10,5 GB. Mehr Arten brauchen ein kompakteres Format, ein eigenes Vorhaben.
