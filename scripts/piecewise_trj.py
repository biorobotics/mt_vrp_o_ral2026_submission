class LinearTrj(object):
  def __init__(self, p0, vel, domain_start, domain_end):
    self.p0 = p0
    self.vel = vel
    self.domain_start = domain_start
    self.domain_end = domain_end
    self.trj_type = 'linear'

  def __call__(self, t):
    if t < self.domain_start or t > self.domain_end:
      assert False, 't outside domain'
    return self.p0 + self.vel*t

class PiecewiseTrj(object):
  def __init__(self, pieces):
    self.pieces = pieces
    self.trj_type = 'piecewise'

  def __call__(self, t):
    for piece in self.pieces:
      if piece.domain_start <= t <= piece.domain_end:
        return piece(t)

    assert False, 't outside domain'
