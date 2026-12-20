# 251. 展开二维向量

中等 · 算法 · [原题](https://leetcode.cn/problems/flatten-2d-vector/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../250/README.md) · [下一题](../252/README.md)

设计一个按行读取不规则二维向量的迭代器，支持判断是否还有元素和读取下一项。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0251.Flatten%202D%20Vector/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 用行列游标按需跳过空行

保留下一次读取的行和列。查询时跨过已耗尽的行，读取时先确认有元素再前移一列。

### 为什么成立

游标只会向前移动，跨行时跳过的都不含未读取元素。多次判断是否还有元素不会额外消费任何值。

时间复杂度为 `完整遍历 O(r+n)，r 为行数，n 为元素数`，辅助空间为 `O(1)，复用输入`。

### 边界条件

连续空行和末尾空行都应跳过，完全没有元素时返回假。

### Python 3

```python
class Vector2D:
    def __init__(self, vec):
        self.a = vec
        self.i = self.j = 0

    def hasNext(self):
        while self.i < len(self.a) and self.j == len(self.a[self.i]):
            self.i += 1
            self.j = 0
        return self.i < len(self.a)

    def next(self):
        if not self.hasNext():
            raise StopIteration
        v = self.a[self.i][self.j]
        self.j += 1
        return v
```

## C++ 与 Java 的实现细节

只在有需要时跳过已经耗尽的行，hasNext 可以反复调用而不消费元素。遍历 r 行、n 个元素的总耗时 O(r+n)，额外空间 O(1)。C++ 要求输入容器在迭代期间保持有效。

### C++

```cpp
class Vector2D {
    const vector<vector<int>>& rows;
    int i = 0, j = 0;

public:
    Vector2D(vector<vector<int>>& vec) : rows(vec) {}
    bool hasNext() {
        while (i < rows.size() && j == rows[i].size()) {
            i++;
            j = 0;
        }
        return i < rows.size();
    }
    int next() {
        hasNext();
        return rows[i][j++];
    }
};
```

### Java

```java
class Vector2D {
    private final int[][] rows;
    private int i, j;
    public Vector2D(int[][] vec) {
        rows = vec;
    }
    public boolean hasNext() {
        while (i < rows.length && j == rows[i].length) {
            i++;
            j = 0;
        }
        return i < rows.length;
    }
    public int next() {
        hasNext();
        return rows[i][j++];
    }
}
```

## 本地复核

Python 3 通过 1053 项断言、C++ 通过 0 + 4 组、Java 通过 0 + 4 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
