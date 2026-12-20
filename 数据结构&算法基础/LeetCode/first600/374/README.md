# 374. 猜数字大小

简单 · 算法 · [原题](https://leetcode.cn/problems/guess-number-higher-or-lower/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../373/README.md) · [下一题](../375/README.md)

在一到 n 中猜一个固定数字，接口会告知猜测偏大、偏小或恰好相等。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/guess-number-higher-or-lower/submissions/764046273/) | 25/25 | 52 ms | 35.85% | 19.1 MB | 20.62% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/guess-number-higher-or-lower/submissions/764146534/) | 25/25 | 50 ms | 51.49% | 19 MB | 62.16% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用反馈方向缩小闭区间

每轮询问候选区间的中点。若反馈为负则猜大了，删除中点及其右侧。反馈为正则删除中点及其左侧。命中可直接返回。

### 为什么成立

每种反馈都能证明被删部分不含目标。剩余区间始终包含唯一的答案，长度每轮至少减半。

时间复杂度为 `O(log n) 次接口调用`，辅助空间为 `O(1)`。

### 边界条件

平台返回 −1 代表当前猜测比目标大，更新方向容易写反。只有一个候选时可以直接返回。

### Python 3 · 基础解

```python
class Solution:
    def guessNumber(self, n):
        lo, hi = 1, n
        while lo < hi:
            mid = (lo + hi) // 2
            result = guess(mid)
            if result < 0:
                hi = mid - 1
            elif result > 0:
                lo = mid + 1
            else:
                return mid
        return lo
```

## 对单调判断做标准库二分

把每个候选 x 映射到 guess(x) 是否小于等于零，在惰性整数区间上寻找第一个真值。

候选小于目标时反馈为正，从目标位置开始反馈为零或负，单调布尔序列的左边界就是目标。

时间为 O(log n)，辅助空间为 O(1)。从下标一开始，避免非法查询零。需要 Python 3.10 或更新版本支持 bisect 的 key 参数。

### Python 3 · 对照解

```python
from bisect import bisect_left


class Solution:
    def guessNumber(self, n):
        return bisect_left(range(n + 1), True, lo=1, key=lambda x: guess(x) <= 0)
```

## C++ 与 Java 的实现细节

每个中点只调用一次猜数接口。负值表示猜大，正值表示猜小，剩一个候选时直接返回。调用次数 O(log n)，额外空间 O(1)。

### C++

```cpp
class Solution {
public:
    int guessNumber(int n) {
        int l = 1, r = n;
        while (l < r) {
            int mid = l + (r - l) / 2, cmp = guess(mid);
            if (cmp == 0) return mid;
            if (cmp < 0)
                r = mid - 1;
            else
                l = mid + 1;
        }
        return l;
    }
};
```

### Java

```java
class Solution extends GuessGame {
    public int guessNumber(int n) {
        int l = 1, r = n;
        while (l < r) {
            int mid = l + (r - l) / 2, cmp = guess(mid);
            if (cmp == 0) return mid;
            if (cmp < 0)
                r = mid - 1;
            else
                l = mid + 1;
        }
        return l;
    }
}
```

## 本地复核

基础解 通过 3 + 82 组、对照解 通过 3 + 82 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
