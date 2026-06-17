# encoding: utf-8
import os

from exps.example.mot.yolox_s_mix_det import Exp as BaseExp


class Exp(BaseExp):
    def __init__(self):
        super(Exp, self).__init__()
        self.exp_name = os.path.split(os.path.realpath(__file__))[1].split(".")[0]
        self.val_ann = "val_half.json"
