# 155. 最小栈

Hot 100 · 第 70 题 · 栈

中等 · 算法 · [原题](https://leetcode.cn/problems/min-stack/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../20/README.md) · [下一题](../394/README.md)

实现入栈、弹栈、读取栈顶和读取当前最小值。

**数据范围与要求**　入栈数覆盖整个有符号 32 位整数范围。最多调用 30,000 次，出栈、读栈顶、取最小值时栈保证非空。所有操作都要求常数时间。

Python 3 本次推荐[基础解](main.py)。与内存击败率最高的版本相比，时间击败率高 20.82 个百分点，内存击败率低 33.33 个百分点。若优先内存，可看[第三解](extended.py)。

C++ 本次推荐[对照解](alternative.cpp)。与内存击败率最高的版本相比，时间击败率高 20.35 个百分点，内存击败率低 0.04 个百分点。官网显示的内存均为 148.9 MB，此处按击败率区分。若优先内存，可看[基础解](solution.cpp)。

Java 本次推荐[对照解](Alternative.java)。与内存击败率最高的版本相比，时间击败率高 3.54 个百分点，内存击败率低 46.22 个百分点。若优先内存，可看[基础解](Solution.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/min-stack/submissions/764029867/) | 46/46 | 96 ms | 75.27% | 31.3 MB | 59.32% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/min-stack/submissions/764187911/) | 46/46 | 116 ms | 30.49% | 32.6 MB | 16.79% |
| [Python 3 · 第三解](extended.py) | [官网通过](https://leetcode.cn/problems/min-stack/submissions/764237729/) | 46/46 | 106 ms | 54.45% | 30.5 MB | 92.65% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/min-stack/submissions/764172856/) | 46/46 | 63 ms | 71.33% | 148.9 MB | 23.84% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/min-stack/submissions/764235078/) | 46/46 | 51 ms | 91.68% | 148.9 MB | 23.80% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/min-stack/submissions/764172897/) | 46/46 | 29 ms | 96.45% | 98.4 MB | 71.16% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/min-stack/submissions/764235101/) | 46/46 | 27 ms | 99.99% | 102.6 MB | 24.94% |

</div>

## 用第二个栈保留历次最小值

主栈保存所有值，新值小于或等于当前最小时也压入最小值栈。弹出的值若恰好等于最小值栈顶，就同步删除一项。

### 手推一例

输入为 `操作 = ["MinStack","push","push","push","pop","getMin","pop","getMin"]`，`参数 = [[],[4],[1],[1],[],[],[],[]]`。

逐步返回值（含构造操作） `[null,null,null,null,null,1,null,4]`。

连续压入两个最小值 1。第一次弹出后，栈中仍有一个 1，最小值不能恢复成 4。第二次弹出后才恢复到 4。

### 为什么成立

每次创下或追平最小值时都保存一次记录。该元素被弹出时，之前被它遮住的最小值恢复到栈顶，所以读取最小值不需要重新遍历。

时间复杂度为 `每次摊销 O(1)`，辅助空间为 `O(n)`。

### 边界条件

连续压入两个 2 再弹出一次，最小值仍应为 2。只在严格变小时记录会丢掉重复最小值。

### 如何选解法

每个位置都保存当时的最小值，读取简单。单设辅助栈时，遇到相等的最小值也要记录次数或重复入栈。差值编码减少每个位置要保存的字段数，但两个 32 位整数的差可能超出 32 位范围，固定宽度实现要提升中间类型。

### Python 3 · 基础解

```python
class MinStack:
    def __init__(self):
        self.values = []
        self.mins = []

    def push(self, value: int) -> None:
        self.values.append(value)
        if not self.mins or value <= self.mins[-1]:
            self.mins.append(value)

    def pop(self) -> None:
        if self.values.pop() == self.mins[-1]:
            self.mins.pop()

    def top(self) -> int:
        return self.values[-1]

    def getMin(self) -> int:
        return self.mins[-1]
```

## Python 3 · 把每一步的最小值存入同一栈帧

每个元素和压入它时的前缀最小值组成一对。弹出一对后，上一步的最小值自然恢复，相同的最小值也无须额外计数。压入和弹出均摊 O(1)，两类读取为 O(1)，共占 O(n) 空间。

### Python 3 · 对照解

```python
class MinStack:
    def __init__(self):
        self.stack = []

    def push(self, val):
        a = self.stack
        minimum = val if not a or val < a[-1][1] else a[-1][1]
        a.append((val, minimum))

    def pop(self):
        self.stack.pop()

    def top(self):
        return self.stack[-1][0]

    def getMin(self):
        return self.stack[-1][1]
```

## Python 3 · 每个位置只存与入栈前最小值的差

差值为负时，新元素成为最小值，弹出时用当前最小值减去差值即可恢复旧值。差值为零也能保留一个相同的最小值。栈顶值等于当前最小值加上差值的非负部分。每次操作均摊时间 O(1)，保存 n 个差值的空间 O(n)。Python 整数可以容纳两个 32 位整数之差，移植到定长整数语言时要先扩宽再相减。

### Python 3 · 第三解

```python
class MinStack:
    def __init__(self):
        self.delta = []
        self.minimum = 0

    def push(self, val):
        if not self.delta:
            self.minimum = val
        change = val - self.minimum
        self.delta.append(change)
        if change < 0:
            self.minimum = val

    def pop(self):
        change = self.delta.pop()
        if change < 0:
            self.minimum -= change

    def top(self):
        change = self.delta[-1]
        return self.minimum if change <= 0 else self.minimum + change

    def getMin(self):
        return self.minimum
```

## C++ 与 Java 的实现细节

每一层入栈时同时记录截至该层的最小值，弹栈后旧的最小值直接恢复。查询 O(1)，动态数组入栈均摊 O(1)，总空间 O(n)。

### C++ · 基础解

```cpp
class MinStack {
    vector<pair<int, int>> data;

public:
    MinStack() = default;
    void push(int value) {
        data.emplace_back(value, data.empty() ? value : min(value, getMin()));
    }
    void pop() { data.pop_back(); }
    int top() { return data.back().first; }
    int getMin() { return data.back().second; }
};
```

## C++ · 只在最小值改变时加一条辅助记录

主栈保存全部值，辅助栈只在新值小于或等于栈顶最小值时入栈。相同最小值要逐次记录，保证弹出一个后仍有正确答案。压入均摊 O(1)，其他操作 O(1)，最坏辅助空间 O(n)。

### C++ · 对照解

```cpp
class MinStack {
    vector<int> data, minimum;

public:
    MinStack() = default;
    void push(int value) {
        data.push_back(value);
        if (minimum.empty() || value <= minimum.back()) minimum.push_back(value);
    }
    void pop() {
        if (data.back() == minimum.back()) minimum.pop_back();
        data.pop_back();
    }
    int top() {
        return data.back();
    }
    int getMin() {
        return minimum.back();
    }
};
```

## Java 实现

### Java · 基础解

```java
class MinStack {
    private int[] values = new int[16], low = new int[16];
    private int size;
    public MinStack() {}
    public void push(int value) {
        if (size == values.length) {
            values = Arrays.copyOf(values, size * 2);
            low = Arrays.copyOf(low, size * 2);
        }
        values[size] = value;
        low[size] = size == 0 ? value : Math.min(low[size - 1], value);
        size++;
    }
    public void pop() {
        size--;
    }
    public int top() {
        return values[size - 1];
    }
    public int getMin() {
        return low[size - 1];
    }
}
```

## Java · 以差值恢复弹栈前的最小值

每个节点只记录入栈值与旧最小值之差。差为负说明该元素刷新了最小值，弹出时用当前最小值减去该差即可还原旧值。使用 long 计算，避免两端 int 相减溢出。使用链栈，无需扩容，每项操作的最坏时间 O(1)，总空间 O(n)。

### Java · 对照解

```java
class MinStack {
    private static class Node {
        long diff;
        Node prev;
        Node(long d, Node p) {
            diff = d;
            prev = p;
        }
    }
    private Node head;
    private long low;
    public MinStack() {}
    public void push(int val) {
        if (head == null) low = val;
        head = new Node((long) val - low, head);
        if (head.diff < 0) low = val;
    }
    public void pop() {
        if (head.diff < 0) low -= head.diff;
        head = head.prev;
    }
    public int top() {
        return (int) (head.diff < 0 ? low : low + head.diff);
    }
    public int getMin() {
        return (int) low;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 1 + 45 组、Python 3 · 对照解 通过 1 + 45 组、Python 3 · 第三解 通过 1 + 45 组、C++ · 基础解 通过 1 + 3 组、C++ · 对照解 通过 1 + 3 组、Java · 基础解 通过 1 + 3 组、Java · 对照解 通过 1 + 3 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 30,000 次操作用于[专项测试](../check_design.py)。在 Hot 100 目录运行 `python3 -B check_design.py --only 155` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
