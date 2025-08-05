import logging
import os

def get_logger():
    logging.basicConfig(
        level=os.environ.get('LOGLEVEL', 'INFO').upper()
    )
    return logging.getLogger(__name__)
