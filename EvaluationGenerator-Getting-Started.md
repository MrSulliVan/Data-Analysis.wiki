The [EvaluationGenerator](https://github.com/MrSulliVan/Data-Analysis/blob/master/EvaluationGenerator.py) is an abstract class to help generate evaluation data for your annotations.

# Usage
It takes a few steps to make an EvaluationGenerator based on your data and model. We will use the [SatnetEvaluationGenerator](https://github.com/MrSulliVan/Data-Analysis/blob/master/Examples/SatnetEvaluationGenerator.py) as an example to explain the usage.

## Create a new class that inherits EvaluationGenerator

To use the EvaluationGenerator, you must create a new class that inherits it:
```python
from EvaluationGenerator import EvaluationGenerator

class SatnetEvaluationGenerator(EvaluationGenerator):
    def __init__(self, annotations):
        super(SatnetEvaluationGenerator, self).__init__(annotations)
```

## Implement _write_tfrecords_file
To make use of the EvaluationGenerator, two abstract methods must be implemented. The first of which is the `_write_tfrecords_file` method. This method is responsible for creating a tfrecords file in your project specific format given annotations and the path to the tfrecords file that will be created.

Both of these abstract methods are extremely project specific, and thus I can only give an example of how they were implemented for SatNet:
```python
    def _write_tfrecords_file(self, annotations, path_to_tfrecords):
        """Write single tfrecords file from annotations

        Args:
            annotations: Annotations to convert into tfrecords file
            path_to_tfrecords: Path to tfrecords file to be created

        Outputs:
            tfrecords file with converted annotations data
        """

        #  Path to root of annotations directory
        files_dir = "path/to/annotations/root"

        # strings to store all paths to sample images and annotations
        image_str = ""
        annot_str = ""

        # List of unique image names based on directory_imagename.png structure
        actual_imagename_list = list()

        # Add all annotations to path strings
        for annotation in annotations:

            actual_imagename_list.append(annotation['image_name'])

            # Get image name without directory name
            directory, image_name = annotation['image_name'].split('_', 1)

            # Append image path to string
            image_str += os.path.join(files_dir,
                                      directory,
                                      "ImageFiles",
                                      image_name.replace('.png',
                                                         '.jpg')) + '\n'

            # Append annotation path to string
            annot_str += os.path.join(files_dir,
                                      directory,
                                      "Annotations",
                                      image_name.replace('.png',
                                                         '.txt')) + '\n'

        # Split image paths into list
        image_path_list = image_str.split('\n')

        # remove the last '' element from the list
        image_path_list = image_path_list[:-1]

        # Split annotation paths into list
        annot_path_list = annot_str.split('\n')

        # remove the last '' element from the list
        annot_path_list = annot_path_list[:-1]

        # Get total number of annotations
        num_examples = len(image_path_list)

        print('Writing to',
              path_to_tfrecords,
              '... Num_records = ',
              num_examples)

        # Build a writer for the tfrecord.
        writer = tf.python_io.TFRecordWriter(path_to_tfrecords)

        # Iterate over all annotations
        for index in tqdm(range(num_examples)):

            # Open and encode image file
            with tf.gfile.GFile(image_path_list[index], 'rb') as fid:

                encoded_jpg = fid.read()

            encoded_jpg_io = io.BytesIO(encoded_jpg)

            image = Image.open(encoded_jpg_io)

            # Make sure image is jpg
            if image.format != 'JPEG':

                print("Image format not JPEG")
                raise ValueError

            key = hashlib.sha256(encoded_jpg).hexdigest()

            # convert to a numpy array:
            image = np.array(image)

            # Get image shape height, width, channels
            h = int(image.shape[0])
            w = int(image.shape[1])
            c = int(image.shape[2])

            # Check if image is RGBA format
            if c == 4:

                print("Image is RGBA, must be RGB")
                raise ValueError

            # Get annotation data from txt file
            annot = read_satnet_annotation_file(annot_path_list[index])

            # Note: annotation data is already normalized:
            ymin_norm = annot['y_min']
            ymax_norm = annot['y_max']

            xmin_norm = annot['x_min']
            xmax_norm = annot['x_max']

            # Get unique image name
            filename = actual_imagename_list[index]

            # Get annotation data based on annotation file
            label = annot['class_id']
            text = [CLASS_TEXT[x].encode('utf8') for x in label]
            difficult_obj = annot['difficult']
            truncated = annot['truncated']
            poses = annot['poses']

            # Create tf example with annotation and image data
            example = tf.train.Example(features=tf.train.Features(feature={
                'image/height': dataset_util.int64_feature(h),
                'image/width': dataset_util.int64_feature(w),
                'image/filename': dataset_util.bytes_feature(
                    filename.encode('utf8')),
                'image/source_id': dataset_util.bytes_feature(
                    filename.encode('utf8')),
                'image/key/sha256': dataset_util.bytes_feature(
                    key.encode('utf8')),
                'image/encoded': dataset_util.bytes_feature(encoded_jpg),
                'image/format': dataset_util.bytes_feature(
                    'jpeg'.encode('utf8')),
                'image/object/bbox/ymin': dataset_util.float_list_feature(
                    ymin_norm),
                'image/object/bbox/ymax': dataset_util.float_list_feature(
                    ymax_norm),
                'image/object/bbox/xmin': dataset_util.float_list_feature(
                    xmin_norm),
                'image/object/bbox/xmax': dataset_util.float_list_feature(
                    xmax_norm),
                'image/object/class/text': dataset_util.bytes_list_feature(
                    text),
                'image/object/class/label': dataset_util.int64_list_feature(
                    label),
                'image/object/difficult': dataset_util.int64_list_feature(
                    difficult_obj),
                'image/object/truncated': dataset_util.int64_list_feature(
                    truncated),
                'image/object/view': dataset_util.bytes_list_feature(poses),
            }))

            # Write example to tfrecords file
            writer.write(example.SerializeToString())

        writer.close()
```
## Implement _infer_and_pickle
The second abstract method that you must implement is the `_infer_and_pickle` method. This method is responsible for running annotations through your model to generate evaluation data, and then putting that data into a dict which is saved into a pickle file.

I will again give the example implementation used for SatNet:
```python
    def _infer_and_pickle(self, tfrecords_file_path, output_dir):
        """Run data through model and generate pickled evaluation data

        Args:
            tfrecords_file_path:Path to tfrecords file to evaluate
            output_dir:Directory to store output data and pickle file

        Outputs:
            pickle file with evaluation data in form:
                {"image_name":['unique_img_name', 'unique_img_name'],
                 "detection_scores":[[score, score],[score, score]],
                 "detection_classes":[[class, class],[class, class]],
                 "detection_boxes":[[box, box],[box, box]],
                 "any other relevant data":etc.
                }
                box should be in form:
                    [ymin, xmin, ymax, xmax]
        """

        # Path to frozen model graph
        frozen_graph_path = "path/to/frozen/path.pb"

        # Path to model label map
        labels_map_path = "path/to/labels/map.pbtxt"

        # Instantiate a batch evaluator
        evaluator = AstroNetEvaluateBatch(
            path_to_frozen_graph=frozen_graph_path,
            path_to_labels_map=labels_map_path)

        # Process tfrecord and generate pickle file with evaluation data
        evaluator.process_tfrecords(tfrecords_file_path,
                                    output_dir,
                                    1,
                                    None,
                                    32,
                                    4)
```
Most of the functionality of this method is hidden behind the [AstroNetEvaluateBatch](https://github.com/JustinFletcher/hpc-tensorflow/blob/f33ff6e1996cc412abf6b827488ad4048a11742a/satnet_study/models/research/object_detection/astro_net_evaluate_batch.py#L43) class which I suggest looking at for more details on what this method should do.

The basic gist of this method is to run the tfrecords files you created from your annotations through your models infer function and then take the output of the infer function and store it into a pickle file with the standardized format. 

The format that must be followed when storing evaluation data is the following:

```python
{
 "image_name":['unique_img_name', 'unique_img_name'],
 "detection_scores":[[score, score],[score, score]],
 "detection_classes":[[class, class],[class, class]],
 "detection_boxes":[[box, box],[box, box]],
 "any other relevant data":etc.
}
```
## Instantiate your class
Once you have implemented all the required methods for your EvaluationGenerator, you can start to use it to generate your data.

In our main we will instantiate the SatNetEvaluationGenerator class with the annotations we want to use:
```python
generator = SatnetEvaluationGenerator(_annotations)
```
**Note:** For help putting your annotations into the correct format, review the [Formatting Annotations](https://github.com/MrSulliVan/Data-Analysis/wiki/Formatting-Annotations) page.

## Generating tfrecords
Now that we have our EvaluationGenerator created, we can generate tfrecords from our annotation data by running the `generate_tfrecords` method:
```python
generator.generate_tfrecords(args.tfrecords_out_directory,
                             args.num_records_gen)
```
This method takes two parameters:
* **output_dir** - The directory to create tfrecords files in.
* **num_records** - The number of records to split annotations into. You have the option to split up your annotations to make it easier to manage, this is defaulted to 1 which will put all your annotations into one tfrecords file.

Running this method will create tfrecords files in the given output_dir with the annotations provided.

## Generating Evaluation Data
Once you have all the tfrecords that you have generated in one folder, you can now run the tfrecords through your model to generate your evaluation data.

To do this we will use the `evaluate_model_on_dataset` method:
```python
generator.evaluate_model_on_dataset(args.tfrecords_directory,
                                    args.evaluations_out_directory,
                                    args.num_records_eval)
```
This method takes three parameters:
* **tfrecords_directory** - The directory containing the tfrecords file(s)
* **output_directory** - The Directory to output evaluation data
* **number_records** - The number of records to evaluate, None=All (default)

This method will run each tfrecords file in the given directory through your `_infer_and_pickle` method which will generate the evaluations pickle file with the required data. 

**Note:** Since this is the part of the process that takes the most time and processing power, you can split your data into multiple tfrecords and then split these tfrecords among multiple machines to run in parallel to speed up the process.

***

That's it! Now that you have the evaluation pickle files, you are ready to use them in the DataAnalyzer!