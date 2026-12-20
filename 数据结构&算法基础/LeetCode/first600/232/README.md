# 232. 用栈实现队列

简单 · 算法 · [原题](https://leetcode.cn/problems/implement-queue-using-stacks/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../231/README.md) · [下一题](../233/README.md)

只用栈操作实现先进先出的队列。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/implement-queue-using-stacks/submissions/764043127/) | 23/23 | 0 ms | 100.00% | 19.4 MB | 17.52% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 两个栈按需翻转队列

新元素压入输入栈。要读或删除队首时，若输出栈已空，就把输入栈全部弹出并压入输出栈。

### 为什么成立

一次倒栈使最早到达的元素位于输出栈顶，且输出栈中所有元素都早于下一批输入。每个元素最多经历一次倒栈，总操作量与元素数成正比。

时间复杂度为 `每次操作均摊 O(1)，单次最坏 O(n)`，辅助空间为 `O(n)`。

### 边界条件

输出栈未空时不能倒入新元素，否则新批次会排在旧元素之前。判空也须同时检查两个栈。

### Python 3

```python
class MyQueue:
    def __init__(self):
        self.ins = []
        self.out = []

    def push(self, x):
        self.ins.append(x)

    def _ready(self):
        if not self.out:
            while self.ins:
                self.out.append(self.ins.pop())

    def pop(self):
        self._ready()
        return self.out.pop()

    def peek(self):
        self._ready()
        return self.out[-1]

    def empty(self):
        return not self.ins and not self.out
```

## C++ 与 Java 的实现细节

写入栈负责接收新元素，读取栈为空时才整批搬运，每个元素只搬一次。单次最坏 O(n)，均摊 O(1)，空间 O(n)。

### C++

```cpp
class MyQueue {
    stack<int> in, out;
    void fill() {
        if (out.empty())
            while (!in.empty()) {
                out.push(in.top());
                in.pop();
            }
    }

public:
    void push(int x) {
        in.push(x);
    }
    int pop() {
        fill();
        int v = out.top();
        out.pop();
        return v;
    }
    int peek() {
        fill();
        return out.top();
    }
    bool empty() {
        return in.empty() && out.empty();
    }
};
```

### Java

```java
class MyQueue {
    private final Deque<Integer> in = new ArrayDeque<>(), out = new ArrayDeque<>();
    private void fill() {
        if (out.isEmpty())
            while (!in.isEmpty())
                out.push(in.pop());
    }
    public void push(int x) {
        in.push(x);
    }
    public int pop() {
        fill();
        return out.pop();
    }
    public int peek() {
        fill();
        return out.element();
    }
    public boolean empty() {
        return in.isEmpty() && out.isEmpty();
    }
}
```

## 本地复核

Python 3 通过 1 + 100 组、C++ 通过 1 + 3 组、Java 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
