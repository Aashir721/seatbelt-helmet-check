# How it works

**The app is an aid. A person decides.** It never declares a violation by itself.

## Answers

| Verdict (API) | On screen | What it really means |
|---|---|---|
| `needs_review` | Needs your check | Look at the picture. The reason says why. |
| `belt_found` | Belt seen | The model saw a belt on the vehicle (on every vehicle it checked). It does not say whose, and it can be wrong, above all on road cameras. |
| `helmet_found` | Helmet found | A helmet was seen for each rider the app noticed. A rider it did not notice is not covered. |
| `no_vehicle` | Nothing to check / No rider to check | The app found nothing it could check. |

The API also knows the verdict `violation`: it is used only as the status of a
case that a person has confirmed, which shows **Violation confirmed**.

Reasons of `needs_review`:

| Reason | On screen | Meaning |
|---|---|---|
| `no_seatbelt` | Belt may be missing | The driver or a passenger may have no seat belt. |
| `belt_not_visible` | Belt not seen | No belt, and no "no belt", could be seen. |
| `no_helmet` | Helmet may be missing | A rider may have no helmet. |
| `helmet_not_visible` | Helmet not seen | A rider's helmet could not be seen. |
| `low_confidence` | Not sure | The app is not sure what it saw. |

**No answer is proof.**

- A missing belt is not proof. A belt can be hidden by the angle, glare, dark
  glass or clothing.
- "Belt seen" and "nothing to check" are not proof either. One visible belt can
  hide the fact that another person has none.
- A "no belt" box is not proof. It is only sent to a person. The default seat
  belt model cannot give one (it only knows belts).

Confirming or dismissing a case is the person's decision, recorded in the case
list.

## One vehicle at a time

In a photo, every car, bus and truck is judged on its own, and every motorcycle
in a helmet check. Each one gets its own answer and, if a person should look at
it, its own evidence picture, number plate and case. The overall answer is that
of the most serious vehicle. Vehicles are numbered from left to right.

- A photo is searched for vehicles and people at two sizes (960 and 640 pixels),
  because each size misses some that the other finds.
- In a photo, a car, bus or truck smaller than 96 pixels on its shorter side is
  not checked, and a note says how many were too far away. Motorcycles have no
  such limit in photos.
- In a video the 96-pixel limit covers motorcycles too, measured with their
  riders.
- At most the 20 largest cars, buses and trucks of a photo are checked, or in a
  helmet check the 20 largest motorcycles.
- The model sometimes draws two boxes around one vehicle. Within one size, the
  app joins them only if they are nearly the same, or if one lies inside the
  other for a motorcycle (often it is boxed once with and once without its
  shadow). Otherwise the vehicle is listed twice. The app prefers that to hiding
  a second vehicle that stands close behind the first.
- Between the two sizes, a box can stand for only one box of the other size. So a
  second vehicle that only one size finds is added, unless its box lies almost
  completely on a vehicle that only the other size finds.
- A belt box counts for a vehicle only if its centre is on that vehicle (with a
  margin of 5%). If it lies on several, it belongs to the smallest.
- A plate that also lies on another vehicle is dropped, because nobody can tell
  whose it is.
- If no car, bus or truck can be checked, the whole photo is judged once, with
  at most one plate and one case. This also covers a person without a vehicle
  (unless there is a motorcycle), for example a photo taken inside a car. A belt
  box then counts only if it is on a car the app sees or, without one, on a
  person. If it sees neither, every box counts.

## How the models see a vehicle

**Seat belts.** A two-class model (one with a "no belt" class, such as our own
trained one) learned from two collections: one of more than 8,000 pictures, many
taken inside cars, and 313 frames of one road camera
([training](training/README.md)). The road frames are whole 16:9 pictures squeezed
to a square, where a driver is only about 25 to 50 pixels. On road camera photos
the model did badly with large drivers: given a cut-out car enlarged, it found
none of the drivers we tried. So the app shows it each car small and narrow, like
the cars in those road frames: the car with a 10% border, the width times 9/16,
and the longer side of the car 224, 256 and 288 pixels. The three answers are
averaged. "No belt" or "belt" wins if it leads by more than 0.1, otherwise the app
is not sure.

A one-class belt model, such as the default one, gets the plain cut-out car once,
enlarged if it is small.

**Helmets.** A person sitting on a motorcycle is a rider. The helmet model looks
at each motorcycle with its riders three times: at 640 pixels, at 480 pixels
narrowed to 3/4 of the width, and at 384 pixels. A head's confidence is averaged
over the three looks. A bare head is flagged from 0.30; a helmet counts only
from 0.55.

Two optional helpers can be [switched on](setup.md#settings): a second helmet model
and a classifier that reads the whole motorcycle with its riders at once. Any of
them can flag a bare head. If none does, the second model decides between "helmet
found" and "not sure". The classifier is not asked about a motorcycle without a
rider.

## Videos

A video is sampled 5 times a second and read twice.

1. The first round finds the vehicles and learns how traffic usually moves at
   each place of the picture.
2. The second round follows each vehicle by that movement, its size and its
   colours, so that it is counted once. Its 3 best pictures are checked, in the
   same way as a photo. If they disagree, a person is asked.

A motorcycle on which the app sees no rider is checked differently: on up to 3
pictures spread over its time in view. It becomes a case only if at least two of
them (or the only one) need a check.

The app would rather split one vehicle into two than mix two. It can still mix them,
above all motorcycles close together (7 of 88 on our [road clips](accuracy.md), where
the picture stood still for a moment), and then one of them can be missed. A vehicle
seen in fewer than 3 samples is not counted.

Vehicles that need a check are listed first. Two sightings with the same stored
plate and the same check are joined, if both need a check and the two were not
seen at the same time. If a person has already decided or deleted the first case,
the later sighting is neither saved nor listed.

## Number plates

Plates are read only for cases that are saved. A number is **stored** only if it
has letters and digits in a Pakistani-style format (such as `ABC-123`) and the
app read it the same way at least twice. Other text, such as digits alone, is
shown but not stored. Text with fewer than 4 letters and digits is not shown.

In a video, a stored number was always read in the evidence picture itself, so that
you can compare the two. A number that was read only in another picture, which does
not show the same thing, is shown but not stored: it could be another vehicle's.

## Limits

General:

- Uploaded photos and videos only. No live camera.
- Photos: up to 20 MB and 25 megapixels, at most 20 vehicles or motorcycles each.
- Videos (MP4, MOV, AVI, MKV, WebM): up to 2 minutes and 200 MB, one at a time,
  the first 300 vehicles. On a CPU, checking takes much longer than the video
  lasts. Only the latest video's result list is kept, until the app stops; saved
  cases stay.
- Cars, buses and trucks smaller than 96 pixels on their shorter side are not
  checked (a photo with none large enough is judged as a whole). In videos this
  covers motorcycles too, measured with their riders.
- A video with fewer than 3 pictures a second is checked, but vehicles can be
  mixed up or missed; the app says so in a note.
- A very fast vehicle, or one in view very briefly, can be missed, and one
  vehicle can appear twice.
- If the same car is seen once with a belt and once flagged, the two stay
  separate results.
- Two vehicles can be listed as one if they cover each other almost completely,
  or if one is inside the other's box and the model never finds both at the same
  size.
- Three-wheelers (auto-rickshaws) are mostly judged like cars.
- Pictures unlike a road camera's, such as a close-up side view of a car, can be
  judged wrongly.

Number plates:

- Plates can be wrong or not read, above all blurry ones. On a road camera plates
  are very small. Check every stored number against the picture.

Helmets:

- **Children on motorcycles are often not seen as riders.**
- A bare-headed person close in front of a parked motorcycle, or in line behind
  it even some metres away, can become a case.
- Riders who are mostly hidden, or whose foot is far below the motorcycle's box,
  can be missed.
