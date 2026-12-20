class SnakeGame {
    private final int w, h;
    private final int[][] food;
    private int score;
    private boolean dead;
    private final Deque<Integer> body = new ArrayDeque<>();
    private final Set<Integer> seen = new HashSet<>();
    public SnakeGame(int width, int height, int[][] food) {
        w = width;
        h = height;
        this.food = food;
        body.add(0);
        seen.add(0);
    }
    public int move(String direction) {
        if (dead) return -1;
        int r = body.getLast() / w, c = body.getLast() % w;
        switch (direction.charAt(0)) {
            case 'U':
                r--;
                break;
            case 'D':
                r++;
                break;
            case 'L':
                c--;
                break;
            default:
                c++;
        }
        int id = r * w + c;
        boolean grow = score < food.length && food[score][0] == r && food[score][1] == c;
        if (r < 0 || r >= h || c < 0 || c >= w
            || (seen.contains(id) && (grow || id != body.getFirst()))) {
            dead = true;
            return -1;
        }
        if (grow)
            score++;
        else
            seen.remove(body.removeFirst());
        seen.add(id);
        body.addLast(id);
        return score;
    }
}
