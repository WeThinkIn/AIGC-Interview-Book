# 155. 最小栈

中等 · 算法 · [原题](https://leetcode.cn/problems/min-stack/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../154/README.md) · [下一题](../156/README.md)

实现入栈、弹栈、读取栈顶和读取当前最小值。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/min-stack/submissions/764029867/) | 46/46 | 96 ms | 75.27% | 31.3 MB | 59.32% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用第二个栈保留历次最小值

主栈保存所有值，新值小于或等于当前最小时也压入最小值栈。弹出的值若恰好等于最小值栈顶，就同步删除一项。

### 为什么成立

每次创下或追平最小值时都保存一次记录。该元素被弹出时，之前被它遮住的最小值恢复到栈顶，所以读取最小值不需要重新遍历。

时间复杂度为 `每次摊销 O(1)`，辅助空间为 `O(n)`。

### 边界条件

连续压入两个 2 再弹出一次，最小值仍应为 2。只在严格变小时记录会丢掉重复最小值。

### Python 3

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

## C++ 与 Java 的实现细节

每一层入栈时同时记录截至该层的最小值，弹栈后旧的最小值直接恢复。查询 O(1)，动态数组入栈均摊 O(1)，总空间 O(n)。

### C++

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

### Java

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

## 本地复核

Python 3 通过 1 + 45 组、C++ 通过 1 + 3 组、Java 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
