def self_consistency(samples):
    # 'samples' es lista de strings; 'mode' es la más frecuente
    counts = Counter(samples)
    mode, freq = counts.most_common(1)[0]
    return mode, freq / len(samples)   # agreement ratio