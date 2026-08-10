import logging

logger = logging.getLogger(__name__)


def connect(cfg):
    """Activate morph_schema or bc_schema from a script config's `connection` section."""
    schema = cfg['connection']['schema']
    logger.info(f"Connecting to {schema} schema")
    if schema == 'morph':
        from eyewire2_datajoint.datajoint.schemas.morph_schema import populate_morph_schema as pop
        schema_name = cfg['connection'].get('schema_name', 'ageuler_eyewire_ii_morph_v2')
        pop.setup(schema_name=schema_name, create_schema=False, create_tables=False)
        from eyewire2_datajoint.datajoint.schemas.morph_schema import morph_schema as tabs
    elif schema == 'bc':
        from eyewire2_datajoint.datajoint.schemas.bc_schema import populate_bc_schema as pop
        schema_name = cfg['connection'].get('schema_name', 'ageuler_eyewire_ii_bc_v2')
        pop.setup(schema_name=schema_name, create_schema=False, create_tables=False)
        from eyewire2_datajoint.datajoint.schemas.bc_schema import bc_schema as tabs
    elif schema == 'glia':
        from eyewire2_datajoint.datajoint.schemas.glia_schema import populate_glia_schema as pop
        schema_name = cfg['connection'].get('schema_name', 'ageuler_eyewire_ii_glia_v2')
        pop.setup(schema_name=schema_name, create_schema=False, create_tables=False)
        from eyewire2_datajoint.datajoint.schemas.glia_schema import glia_schema as tabs
    else:
        raise ValueError(f"Unknown connection.schema {schema!r}, expected 'morph' or 'bc'")
    logger.debug(f"Activated schema module: {tabs}")
    return tabs
