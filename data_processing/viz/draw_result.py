import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from data_processing import config as cfg     # every path of the project
import cv2
import numpy as np
import kanjize

import re
import ast

from PIL import Image, ImageDraw, ImageFont

import os
import xml.etree.ElementTree as ET


class ResDrawer:
    def __init__(self):
        self.resource_path = cfg.IMAGE_DIR + "/"
        self.npz_path = cfg.VINVL_DIR + "/"
        self.anaotation_path = cfg.XML_DIR + "/"
        self.save_path = os.path.join(cfg.FIGURE_DIR, "res/")

    def draw_boxes_on_image(self, image_path, boxes, color=(0, 255, 0), thickness=2, save_path=None, cropped=False):
        """
        Draws bounding boxes with Japanese labels on an image (PIL, for the Japanese font).

        Args:
            image_path (str): path of the image
            boxes (List or ndarray): [N, 4], one (x1, y1, x2, y2) per row
            entities (List[str]): the label of each box
            color (tuple): box colour (B, G, R)
            thickness (int): line width
            save_path (str): if not None, the image is saved here
        """
        # a font with Japanese glyphs (check the path)
        font_path = "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf"
        font = ImageFont.truetype(font_path, 36)

        # read the image (OpenCV -> RGB -> PIL)
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"cannot read the image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image)
        draw = ImageDraw.Draw(image_pil)

        count = 0
        # boxes and labels
        for box in boxes:
            count += 1
            x1, y1, x2, y2 = map(int, box)

            # draw the boxes with PIL
            for i in range(thickness):  # repeat to get the line thickness
                draw.rectangle([x1 - i, y1 - i, x2 + i, y2 + i], outline=color)

        # back to BGR to save
        image_result = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
        if save_path:
            cv2.imwrite(save_path, image_result)
    
    def draw_boxes_and_label_on_image(self, image_path, boxes, entities=[], color=(0, 255, 0), thickness=6, save_path=None, cropped=False):
        """
        Draws bounding boxes with Japanese labels on an image (PIL, for the Japanese font).

        Args:
            image_path (str): path of the image
            boxes (List or ndarray): [N, 4], one (x1, y1, x2, y2) per row
            entities (List[str]): the label of each box
            color (tuple): box colour (B, G, R)
            thickness (int): line width
            save_path (str): if not None, the image is saved here
        """
        # a font with Japanese glyphs (check the path)
        font_path = "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf"
        font = ImageFont.truetype(font_path, 36)

        # read the image (OpenCV -> RGB -> PIL)
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"cannot read the image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image)
        draw = ImageDraw.Draw(image_pil)

        flag = True
        count = 0
        
        # boxes and labels
        for box, label in zip(boxes, entities):
            count += 1
            if isinstance(label, int):
                label = kanjize.number2kanji(label)
            x1, y1, x2, y2 = map(int, box)

            # draw the boxes with PIL
            for i in range(thickness):  # repeat to get the line thickness
                draw.rectangle([x1 - i, y1 - i, x2 + i, y2 + i], outline=color)
                
            # crop the image
            if cropped:
                print("cropped.")
                cropped_image = image[y1:y2, x1:x2]
                cropped_image = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2RGB)

                cv2.imwrite(self.save_path + "cropped_" + str(count) + ".jpg", cropped_image)
                
            # text background, sized with Pillow
            text_width, text_height = draw.textsize(label, font=font)
            text_x = x1
            text_y = y1 - text_height - 4 if y1 - text_height - 4 > 0 else y1 + 4

            if flag:
                # label background
                draw.rectangle(
                    [(text_x, text_y), (text_x + text_width, text_y + text_height)],
                    fill=(color[0], color[1], color[2])
                )
                # write the label
                draw.text((text_x, text_y), label, font=font, fill=(255, 255, 255))
            else:
                # label background
                draw.rectangle(
                    [(text_x - x1 + x2 - text_width, text_y), (text_x - x1 + x2, text_y + text_height)],
                    fill=(color[0], color[1], color[2])
                )
                draw.text((text_x - x1 + x2 - text_width, text_y), label, font=font, fill=(255, 255, 255))

            flag = not flag

        # back to BGR to save
        image_result = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
        if save_path:
            cv2.imwrite(save_path, image_result)
    
    def draw_res(self, id, title, Pred, GT):
        resource_filename = self.resource_path + id + ".jpg"
        npz_filename = self.npz_path + id + ".jpg.npz"
        anotation_filename = self.anaotation_path + id + ".xml"
        
        # original picture
        self.draw_boxes_and_label_on_image(resource_filename, boxes=[], color=(255,0,0), save_path=self.save_path + id + ".jpg", cropped=True)
        
        
        # read the xml (Pascal VOC)
        tree = ET.parse(anotation_filename)
        root = tree.getroot()
        
        gt_boxes = []
        gt_labels = []
        for obj in root.findall('object'):
            label = obj.find('name').text
            bbox = obj.find('bndbox')
            box = [
                int(bbox.find('xmin').text),
                int(bbox.find('ymin').text),
                int(bbox.find('xmax').text),
                int(bbox.find('ymax').text)
            ]
            gt_boxes.append(box)
            gt_labels.append(label)

        # read the npz (VinVL format)
        npz = np.load(npz_filename)
        npz_boxes = npz['bounding_boxes']  # shape: (N, 4), format: x1, y1, x2, y2
        print("len:", len(npz_boxes))
        self.draw_boxes_and_label_on_image(resource_filename, entities=range(len(npz_boxes)), boxes=npz_boxes, color=(0,0,255), save_path=self.save_path + id + "_detected.jpg", cropped=True)
        
        # take everything inside square brackets
        # Original
        matches = re.findall(r'\[.*?\]', GT)
        arrays = [ast.literal_eval(m) for m in matches]
        boxes = []
        for array in arrays:
            for a in array:
                boxes.append(npz_boxes[a])
                
        # the first field of each entity, by regular expression
        # True
        entities = re.findall(r'\(([^,]+?)\s*,', GT)
        self.draw_boxes_and_label_on_image(resource_filename, entities=entities, boxes=boxes, color=(255,0,0), save_path=self.save_path + id + "_true.jpg")
        
        # Pred
        boxes = []
        matches = re.findall(r'\[.*?\]', Pred)
        arrays = [ast.literal_eval(m) for m in matches]
        print(arrays)
        for array in arrays:
            boxes.append(npz_boxes[array[0]])
            
        # the first field of each entity, by regular expression
        entities = re.findall(r'\(([^,]+?)\s*,', Pred)
        self.draw_boxes_and_label_on_image(resource_filename, entities=entities, boxes=boxes, color=(0,255,0), save_path=self.save_path + id + "_pred.jpg")

    

def main():
    id = "NDL-112-07-091"
    title = "「なでしこ権　河原崎権十郎」 "
    Pred = "Pred: (なでしこ権 , [6] , <<役目>> ) (河原崎権十郎 , [6] , <<役者>> ) "
    GT = "GT: (なでしこ権 , [6, 10] , <<役目>> ) (河原崎権十郎 , [6, 10] , <<役者>> ) "
    
    # id = "Ebi0001(03)"
    # title = "「照手姫　尾上多賀之丞」「鬼瓦銅八　市川団升」"
    # Pred = "Pred: (照手姫 , [13] , <<役目>> ) (尾上多賀之丞 , [18] , <<役者>> ) (鬼瓦銅八 , [13] , <<役目>> ) (市川団升 , [13] , <<役者>> ) "
    # GT = "GT: (照手姫 , [5] , <<役目>> ) (尾上多賀之丞 , [5] , <<役者>> ) (鬼瓦銅八 , [2] , <<役目>> ) (市川団升 , [2] , <<役者>> ) "
    
    # id = "arcUP5146"
    # title = "「僧沙悟浄　市川寿三蔵」「八戒律　関三十郎」"
    # Pred = "Pred: (僧沙悟浄 , [12] , <<役目>> ) (市川寿三蔵 , [2] , <<役者>> ) (八戒律 , [12] , <<役目>> ) (関三十郎 , [2] , <<役者>> ) "
    # GT = "GT: (僧沙悟浄 , [18] , <<役目>> ) (市川寿三蔵 , [18] , <<役者>> ) (八戒律 , [2, 6, 10, 12] , <<役目>> ) (関三十郎 , [2, 6, 10, 12] , <<役者>> ) "
    
    # id = "NDL-107-00-045"
    # title = "「玉屋新兵衛　沢村訥升」「佐原屋半四郎　市川子団次」 "
    # Pred = "Pred: (新兵衛 , [18] , <<役目>> ) (沢村升 , [0] , <<役者>> ) (佐原屋半四郎 , [0] , <<役目>> ) (市川子団次 , [0] , <<役者>> ) "
    # GT = "GT: (新兵衛 , [0, 3] , <<役目>> ) (沢村升 , [0, 3] , <<役者>> ) (半四郎 , [1, 11, 16, 17] , <<役目>> ) (市川子団次 , [1, 11, 16, 17] , <<役者>> ) "
    
    id = "NDL-106-00-065"
    title = "「花合春之取組」_「雷電_河原崎三升」「朝日嶽_中村富十郎」"
    Pred = "Pred: (雷電 , [12] , <<替名>> ) (河原崎三升 , [3] , <<役者>> ) (中村富十郎 , [4] , <<役者>> ) "
    GT = "GT: (雷電 , [4] , <<替名>> ) (河原崎三升 , [4] , <<役者>> ) (朝日嶽 , [0] , <<替名>> ) (中村富十郎 , [0] , <<役者>> ) ) "
    
    drawer = ResDrawer()
    drawer.draw_res(id, title, Pred, GT)
    return
    
    
if __name__ == "__main__":
    main()