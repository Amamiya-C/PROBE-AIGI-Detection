from mmengine import Registry

PREFERENCE_MODEL_FUNC_BUILDERS = Registry('preference_model_func_builders')


def get_preference_model_func(cfg, device):
    type = cfg.pop('type')
    cfg.device = device
    preference_model_func_builder = PREFERENCE_MODEL_FUNC_BUILDERS.get(type)
    preference_model_func = preference_model_func_builder(cfg)
    return preference_model_func
