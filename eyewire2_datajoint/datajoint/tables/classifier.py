from abc import abstractmethod
from datetime import datetime

import datajoint as dj


class ClassifierTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        definition = f"""
        classifier_id : tinyint unsigned
        ---
        classifier_name: varchar(16)
        valid_cellclass : <blob>  # List of valid classes for the classifier
        time_stamp : timestamp  # Timestamp of when the classifier was added
        """
        return definition

    def add1(self,
                classifier_name: str,
                valid_cellclass: list,
                classifier_id=1,
             ):

        time_stamp = datetime.now()

        self.insert1(
            {'classifier_id': classifier_id,
             'classifier_name': classifier_name,
             'valid_cellclass': valid_cellclass,
             'time_stamp': time_stamp},
            skip_duplicates=True
        )


class LabelsTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_classifier
        -> self.tab_cell
        ---
        label1: varchar(63)  # Most likely label for the cell class
        label2 = NULL: varchar(63)  # Alternative label for the cell class
        label3 = NULL: varchar(63)  # Alternative label for the cell class
        label1_prob : float32  # Probability of label1
        label2_prob = NULL : float32  # Probability of label2
        label3_prob = NULL : float32  # Probability of label3
        """
        return definition

    @property
    @abstractmethod
    def tab_classifier(self):
        pass

    @property
    @abstractmethod
    def tab_cell(self):
        pass

    @property
    @abstractmethod
    def tab_cellclass(self):
        pass

    @property
    def key_source(self):
        try:
            return self.tab_classifier.proj() * self.tab_cell.proj()
        except (AttributeError, TypeError):
            pass

    def add1(self, classifier_id, classifier_name, cell, ew, label1, label2=None, label3=None,
             label1_prob=0.0, label2_prob=None, label3_prob=None, exists='overwrite'):

        valid_cellclass, classifier_name_ = (
                self.tab_classifier & {'classifier_id': classifier_id, 'classifier_name': classifier_name}).fetch1(
            'valid_cellclass', 'classifier_name')

        if classifier_name != classifier_name_:
            raise ValueError(f"Classifier name {classifier_name} does not match classifier_id {classifier_id}.")


        if valid_cellclass:
            cellclasses = (self.tab_cellclass & {'cell': cell}).fetch('cellclass')
            cellclasses = [cc for cc in cellclasses if cc]
            cellclass = cellclasses[0] if cellclasses else None
            if not cellclass in valid_cellclass:
                raise ValueError(f"Cellclass {cellclass} for cell {cell} is not in valid_cellclass {valid_cellclass}.")


        key = {'ew': ew, 'cell': cell, 'classifier_id': classifier_id}

        row = {
            **key,
            'label1': label1[:63],
            'label2': label2[:63],
            'label3': label3[:63],
            'label1_prob': label1_prob,
            'label2_prob': label2_prob,
            'label3_prob': label3_prob
        }

        if len(self & key) == 0:
            self.insert1(row)
        else:
            if exists == 'skip':
                return
            elif exists == 'overwrite':
                self.update1(row)
            else:
                raise NotImplementedError(exists)
