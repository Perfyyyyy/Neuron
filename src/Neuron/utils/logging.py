import logging
import sys

def getLogger(name = 'Neuron', level = logging.INFO, file = None):
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    formatter = logging.Formatter('%(asctime)s | %(message)s', '%H:%M:%S')

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    handlers = [logging.StreamHandler(sys.stdout)]
    if file is not None:
        handlers.append(logging.FileHandler(file, encoding = 'utf-8'))

    for handler in handlers:
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger