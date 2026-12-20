# 276. 栅栏涂色

中等 · 算法 · [原题](https://leetcode.cn/problems/paint-fence/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../275/README.md) · [下一题](../277/README.md)

用 k 种颜色粉刷 n 根栅栏，统计不会连续三根同色的方案数。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0276.Paint%20Fence/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 按结尾两根柱子是否同色分类

记录末尾同色的一对和末尾只有一根当前颜色的方案数。追加相同颜色时只能来自后者，追加不同颜色时每个旧方案有 k 减一种选择。

### 为什么成立

两类状态互斥且覆盖全部合法方案。最后一段达到两根之后就不能再延长，转移恰好排除了三连色。

时间复杂度为 `O(n)`，辅助空间为 `O(1) 个计数变量`。

### 边界条件

一根柱子有 k 种涂法。只有一种颜色且至少三根时没有方案。

### Python 3

```python
class Solution:
    def numWays(self, n, k):
        if n == 0:
            return 0
        diff, same = k, 0
        for _ in range(1, n):
            same, diff = diff, (same + diff) * (k - 1)
        return same + diff
```

## C++ 与 Java 的实现细节

以最后两根同色和异色分别计数。同色只能接在此前的异色状态后，异色可以从任意状态换成其余 k−1 种颜色。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int numWays(int n, int k) {
        if (n == 0) return 0;
        long long same = 0, diff = k;
        for (int i = 1; i < n; i++) {
            long long old = diff;
            diff = (diff + same) * (k - 1);
            same = old;
        }
        return (int)(same + diff);
    }
};
```

### Java

```java
class Solution {
    public int numWays(int n, int k) {
        if (n == 0) return 0;
        long same = 0, diff = k;
        for (int i = 1; i < n; i++) {
            long old = diff;
            diff = (diff + same) * (k - 1);
            same = old;
        }
        return (int) (same + diff);
    }
}
```

## 本地复核

Python 3 通过 28 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
