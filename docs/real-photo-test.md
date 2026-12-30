# Test on real photos and a real video

On 2026-12-30 the finished app, with our own models and the two
[helmet helpers](accuracy.md#with-the-two-optional-helpers), was tried on real
pictures from places it had never been measured on. Nothing in the app was changed
or tuned for them.

**The app is clearly weaker on new cameras than on the road camera of
[Results](accuracy.md).** That is why a person has to look at every case.

| Test | Right | Sent to a person as "not sure" | Wrong or not found |
|---|---|---|---|
| Helmets, 16 photos, 28 motorcycles | 16 (57%) | 6 | 6 |
| Helmets, one video, 8 motorcycles | 6 (75%) | 1 | 1 |
| Seat belts, 102 photos, 113 drivers | 50 (44%) | 43 | 20 |

## Helmets

Openly licensed street photos from Flickr. For each motorcycle that is large enough to
judge by eye, an AI assistant noted whether every rider wears a helmet; this was **not
double-checked**.

| Photos | "Helmet may be missing" | Not sure | "Helmet found" | Motorcycle not found |
|---|---|---|---|---|
| 10 motorcycles with a bare head | **9** | 1 | 0 | 0 |
| 18 motorcycles, all with helmets | 4 (false alarm) | 5 | 7 | 2 |

So a bare head was rarely overlooked, but helmets were often not recognised. The two
motorcycles that were not found are one hidden behind its load and one cut off by the
edge of the photo.

The video is 38 seconds of a street in Bangkok in the rain. Of its 8 motorcycles large
enough to check, 6 were answered correctly, among them the one rider without a helmet.
One went to a person. One was wrong: the app did not notice a passenger, who seems to
have no helmet.

Every answer: [real-photo-test.csv](real-photo-test.csv).

## Seat belts

102 photos from elevated road cameras, looking through the windscreen, with the labels
of the [seat belt data set of J. Mar](https://github.com/JonathanMar/seatbelt-training)
(its 306 test images, without repeats and without images that were rotated or have
black corners). The images belong to their authors, so none is shown here. Whether some
are also part of the large collection our model learned from is not known.

| Drivers | "No belt" | Not sure or not seen | "Belt seen" | Nothing checked |
|---|---|---|---|---|
| 49 without a belt | **20** | 17 | 11 (missed) | 1 |
| 64 with a belt | 7 (false alarm) | 26 | 30 | 1 |

The data set stores the photos squeezed into squares. For this table they were widened
again to 16:9, probably close to their original shape. **Given squeezed, as they are,
only 10 of the 113 answers were right.** So give the app photos in their natural shape.

In the Bangkok video the app also looked at 27 cars, vans and buses for seat belts. The
glass reflects so much that nobody could judge them by eye; the app sent 24 to a person
and said "belt seen" for 3, which nothing in the pictures supports.

## Number plates

Not measured here. In the photos of this page, plates were blurred or masked before
they were published.

## The pictures in this documentation

The screenshots in [images](images/) show the real app with its real answers, right and
wrong ones, on the four sources marked with a star below. To protect people:

- in the photos, faces and number plates were blurred **before** the check. The answers
  for the riders in front are the same as for the untouched photos;
- in the video, faces were blurred **after** the check, only in the pictures shown.

A case marked "Violation confirmed" in them only shows how the screen works. It says
nothing about the people.

| File in the table | Title, author | Licence |
|---|---|---|
| bike01 | [look ahead](https://www.flickr.com/photos/46646401@N06/14249981151), amira_a | CC BY 2.0 |
| bike02 * | [Motorcycling](https://www.flickr.com/photos/64355152@N07/14708327341), NDDOT Photos | public domain |
| bike03 | [Ready Steady Gooo.](https://www.flickr.com/photos/69062568@N02/11176218333), Tiomax80 | CC BY 2.0 |
| bike04 | [Crazy Motorbikes](https://www.flickr.com/photos/58008689@N00/7981872959), duboff | CC BY 2.0 |
| bike06 | [Art of Transportation](https://www.flickr.com/photos/31638323@N08/6161819618), staffan.scherz | CC BY 2.0 |
| bike07 | [Freedom Day Bikers](https://www.flickr.com/photos/30928442@N08/5141837641), christian.senger | CC BY-SA 2.0 |
| bike08 | [Meat break](https://www.flickr.com/photos/131814204@N04/39702689000), Go-tea 郭天 | CC BY 2.0 |
| bike09 | [Recreating the Collision](https://www.flickr.com/photos/44124348109@N01/5425881253), jurvetson | CC BY 2.0 |
| bike10 | [Directing Traffic](https://www.flickr.com/photos/85209414@N00/2863716481), Ian @ ThePaperboy.com | CC BY 2.0 |
| new01 | [Lonesome](https://www.flickr.com/photos/131814204@N04/53392746770), Gauthier 郭天 | CC BY 2.0 |
| new02 | [DSC_9027](https://www.flickr.com/photos/194424926@N05/54273546835), PattayaPatrol | CC BY-SA 2.0 |
| new03 | [Thai police officers riding a scooter](https://www.flickr.com/photos/52775988@N00/55591048828), Mussi Katz | CC0 |
| new04 | [DSC_6454](https://www.flickr.com/photos/194424926@N05/54073122588), PattayaPatrol | CC BY-SA 2.0 |
| new05 | [DSC_6453](https://www.flickr.com/photos/194424926@N05/54073320660), PattayaPatrol | CC BY-SA 2.0 |
| new06 | [DSC_6433](https://www.flickr.com/photos/194424926@N05/54073196059), PattayaPatrol | CC BY-SA 2.0 |
| new07 * | [DSC_6532](https://www.flickr.com/photos/194424926@N05/54196392011), PattayaPatrol | CC BY-SA 2.0 |
| cars at a junction * | [Random Combo](https://www.flickr.com/photos/26978304@N08/5980182683), thienzieyung | CC BY 2.0 |
| street-in-the-rain * | [Bangkok buses and traffic in the rain](https://archive.org/details/bangkok-traffic-in-the-rain), Karel Kulhavý | CC BY-SA 4.0 |

Licences: [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/),
[CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/),
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/),
[CC0](https://creativecommons.org/publicdomain/zero/1.0/). The screenshots that
contain these pictures are shared under CC BY-SA 4.0, not under the licence of the code.
