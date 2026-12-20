# 341. 扁平化嵌套列表迭代器

中等 · 算法 · [原题](https://leetcode.cn/problems/flatten-nested-list-iterator/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../340/README.md) · [下一题](../342/README.md)

逐项读取任意嵌套列表中的整数，要求顺序与从左到右完全展开后相同。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/flatten-nested-list-iterator/submissions/764045225/) | 43/43 | 78 ms | 8.77% | 21.6 MB | 60.53% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/flatten-nested-list-iterator/submissions/764146235/) | 43/43 | 64 ms | 76.99% | 21.6 MB | 61.06% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用嵌套迭代器栈按需取得下一个整数

每层只保存一个可继续读取的迭代器。遇到子列表就压入新迭代器，耗尽一层就弹出，遇到整数则缓存并等待 next 读取。

### 为什么成立

栈顶表示当前深度优先遍历的最内层，返回外层时会从刚才的子列表之后继续。缓存让任意多次 hasNext 都不会消耗下一个整数。n 包含子列表和整数，h 为嵌套深度。

时间复杂度为 `遍历全部 O(n)`，辅助空间为 `O(h)`。

### 边界条件

空列表要跳过。零也是有效整数，缓存判空应明确检查 None。

### Python 3 · 基础解

```python
class NestedIterator:
    def __init__(self, nestedList):
        self.stack = [iter(nestedList)]
        self.buffer = None

    def next(self):
        if self.buffer is None:
            self.hasNext()
        value = self.buffer
        self.buffer = None
        return value

    def hasNext(self):
        if self.buffer is not None:
            return True
        while self.stack:
            item = next(self.stack[-1], None)
            if item is None:
                self.stack.pop()
            elif item.isInteger():
                self.buffer = item.getInteger()
                return True
            else:
                self.stack.append(iter(item.getList()))
        return False
```

## 构造时用栈展开全部整数

把子列表逆序压栈，遇到整数就写进结果数组。构造完成后用下标记录下一项，查询时只比较下标与数组长度。

栈顶始终是深度优先从左到右尚未访问的第一项。展开列表时让它的第一个子项先出栈，因此写入顺序与题目要求一致。

时间为 构造 O(N)，每次查询 O(1)，辅助空间为 O(N)。整份数据只需读取一小段时，主版可以少做展开。这里以预处理和额外存储换取稳定的常数时间查询，空列表不会产生占位。

### Python 3 · 对照解

```python
class NestedIterator:
    def __init__(self, nestedList):
        pending = list(reversed(nestedList))
        flat = []
        while pending:
            item = pending.pop()
            if item.isInteger():
                flat.append(item.getInteger())
            else:
                pending.extend(reversed(item.getList()))
        self.values = flat
        self.i = 0

    def next(self):
        i = self.i
        self.i = i + 1
        return self.values[i]

    def hasNext(self):
        return self.i < len(self.values)
```

## C++ 与 Java 的实现细节

栈中只保留当前路径上尚未走完的列表。hasNext 跳过空列表并定位下一个整数，连续调用也不会跳过有效值。完整遍历耗时 O(嵌套对象总数)，额外空间 O(嵌套深度)。

### C++

```cpp
class NestedIterator {
    using It = vector<NestedInteger>::const_iterator;
    vector<pair<It, It>> levels;

public:
    NestedIterator(vector<NestedInteger>& input) {
        levels.emplace_back(input.begin(), input.end());
    }
    bool hasNext() {
        while (!levels.empty()) {
            auto& [it, end] = levels.back();
            if (it == end) {
                levels.pop_back();
                continue;
            }
            if (it->isInteger()) return true;
            const auto& sub = (it++)->getList();
            levels.emplace_back(sub.begin(), sub.end());
        }
        return false;
    }
    int next() {
        hasNext();
        return (levels.back().first++)->getInteger();
    }
};
```

### Java

```java
public class NestedIterator implements Iterator<Integer> {
    private final Deque<Iterator<NestedInteger>> levels = new ArrayDeque<>();
    private Integer pending;
    public NestedIterator(List<NestedInteger> nestedList) {
        levels.push(nestedList.iterator());
    }
    public boolean hasNext() {
        if (pending != null) return true;
        while (!levels.isEmpty()) {
            var it = levels.peek();
            if (!it.hasNext()) {
                levels.pop();
                continue;
            }
            var x = it.next();
            if (x.isInteger()) {
                pending = x.getInteger();
                return true;
            }
            levels.push(x.getList().iterator());
        }
        return false;
    }
    public Integer next() {
        if (!hasNext()) throw new NoSuchElementException();
        int x = pending;
        pending = null;
        return x;
    }
}
```

## 本地复核

基础解 通过 2 + 65 组、对照解 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
