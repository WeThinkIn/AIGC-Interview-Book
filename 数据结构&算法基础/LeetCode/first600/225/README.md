# 225. 用队列实现栈

简单 · 算法 · [原题](https://leetcode.cn/problems/implement-stack-using-queues/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../224/README.md) · [下一题](../226/README.md)

只用标准队列操作实现后进先出的栈。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/implement-stack-using-queues/submissions/764042851/) | 22/22 | 0 ms | 100.00% | 19.5 MB | 5.48% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 单队列入栈后轮转旧元素

新值从队尾加入后，将之前的每个元素依次从队首取出并放回队尾。读取和删除栈顶都在队首进行。

### 为什么成立

旋转后新值到达队首，旧元素间的相对顺序不变，因此队列从前往后始终对应从栈顶到栈底的顺序。

时间复杂度为 `入栈 O(n)，其余操作 O(1)`，辅助空间为 `O(n)`。

### 边界条件

只轮转插入前的队列长度。多移动一次会把新元素送回队尾。

### Python 3

```python
from collections import deque


class MyStack:
    def __init__(self):
        self.q = deque()

    def push(self, x):
        self.q.append(x)
        for _ in range(len(self.q) - 1):
            self.q.append(self.q.popleft())

    def pop(self):
        return self.q.popleft()

    def top(self):
        return self.q[0]

    def empty(self):
        return not self.q
```

## C++ 与 Java 的实现细节

入栈时将队列原有元素轮转到新元素后面，让队首始终对应栈顶。入栈 O(n)，出栈、查看栈顶和判空 O(1)，占用 O(n) 空间。

### C++

```cpp
class MyStack {
    queue<int> q;

public:
    void push(int x) {
        int n = q.size();
        q.push(x);
        while (n--) {
            q.push(q.front());
            q.pop();
        }
    }
    int pop() {
        int x = q.front();
        q.pop();
        return x;
    }
    int top() {
        return q.front();
    }
    bool empty() {
        return q.empty();
    }
};
```

### Java

```java
class MyStack {
    private final Queue<Integer> q = new ArrayDeque<>();
    public void push(int x) {
        int n = q.size();
        q.add(x);
        while (n-- > 0)
            q.add(q.remove());
    }
    public int pop() {
        return q.remove();
    }
    public int top() {
        return q.element();
    }
    public boolean empty() {
        return q.isEmpty();
    }
}
```

## 本地复核

Python 3 通过 1 + 100 组、C++ 通过 1 + 3 组、Java 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
