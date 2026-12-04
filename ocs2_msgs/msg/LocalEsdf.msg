# Distances in meters; origin is the CENTER of cell [0,0,0].
# C-order storage: index = (x * size[1] + y) * size[2] + z.
std_msgs/Header header
geometry_msgs/Point origin
float64 resolution
uint32[3] size
float32[] distances
MovingObstacle[] moving_obstacles
