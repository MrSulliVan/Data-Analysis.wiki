Since every object detection model is structured differently, a standardized annotation format was needed.

We decided that each annotation should be in the form of a dictionary.
Only three main keys need to be used when converting your annotations to the standardized form:
* **"image_name"** - A list of **unique** image names(or just unique names) for each annotation.
* **"object_classes"** - A list containing the object class for each ground truth object.
[class,class] classes can be integers or strings
* **"object_boxes"** - A list containing the object box for each ground truth object.
[box,box] boxes can be in the form [ymin, xmin, ymax, xmax] or [x, y, width, height].
### Example
Using SatNet as an example, we store our annotations in text files where each text file contains a line for each ground truth object in the image.
The annotations and images are in a directory structure like the following:
```
Source
├───site1
│   ├───Annotations
│   │       sat_1234.0001.txt
│   │       sat_1234.0002.txt
│   │       sat_1234.0003.txt
│   └───ImageFiles
│           sat_1234.0001.jpg
│           sat_1234.0002.jpg
│           sat_1234.0003.jpg
├───site2
    ├───Annotations
    │       sat_1234.0001.txt
    │       sat_1234.0002.txt
    │       sat_1234.0003.txt
    └───ImageFiles
            sat_1234.0001.jpg
            sat_1234.0002.jpg
            sat_1234.0003.jpg
```
So to convert this to the required format, we must first extract all the relevant information from the text file and end up with:
```
directory = "site1"
filename = "sat_1234.0001.txt"
gt1 = x1, y1, w1, h1, class1
gt2 = x2, y2, w2, h2, class2
```
Which we then put into our three required dictionary keys:
```
{
 "image_name": directory + "_" + filename,
 "object_classes": [class1, class2],
 "object_boxes": [[x1, y1, w1, h1],[x2, y2, w2, h2]]
}
```
**Note:** Since we can have the same filenames in each of our site directories, we need to make sure the image_name is unique by combining the directory they are in with the filename.

We throw each of these dicts into a list to form our annotations list.

***
We take all of the above and compile it into a simple method:
```python
def get_satnet_annotations(root_directory):
    """Retrieve annotations from files and convert to list of dicts

    Args:
        root_directory: Root directory containing annotation directories

    Returns:
        list of dictionaries containing annotations
    """

    print("Retrieving annotations:")

    annotations = list()

    directories = sorted([f for f in os.listdir(root_directory)
                          if os.path.isdir(os.path.join(root_directory, f))])

    for f in tqdm(directories):

        annotations_path = os.path.join(root_directory, f, 'Annotations')

        # get the list of annotation files in the Annotations directory:
        annotations_list = sorted(_get_files(annotations_path, '.txt'))

        for annotation_file in annotations_list:

            # open the annotations file and read it:
            with open(annotation_file) as fptr:

                file_str = fptr.read()

                # separate text into lines and parse each line
                text_list = file_str.split('\n')

                # drop the last element in the list: ''
                text_list = text_list[:-1]

                # skip the file if it has less than two objects:
                if len(text_list) > 1:

                    first_object = text_list[0].split()

                    annotation = {"image_name": first_object[0] + "_" + first_object[1].replace(".fits", ".png"),
                                  "object_classes": list(),
                                  "object_boxes": list()}

                    for obj in text_list:

                        object_fields = obj.split()

                        annotation["object_classes"].append(int(object_fields[2]))

                        object_box = [float(object_fields[3]),
                                      float(object_fields[4]),
                                      float(object_fields[5]),
                                      float(object_fields[6])]

                        annotation["object_boxes"].append(object_box)

                    annotations.append(annotation)

    return annotations
```

We can now use this method to load our formatted annotations into our EvaluationGenerator and DataAnalyzer.