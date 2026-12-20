# 69. x 的平方根

简单 · 算法 · [原题](https://leetcode.cn/problems/sqrtx/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../68/README.md) · [下一题](../70/README.md)

不使用幂函数，求非负整数平方根的向下取整。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/sqrtx/submissions/764035319/) | 1019/1019 | 2 ms | 75.73% | 19 MB | 78.69% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 从平方根上界做整数牛顿迭代

利用二进制位数选一个不小于真实平方根的二次幂。把当前估计 r 与 x 整除 r 的商取整数平均，直到估计不再下降。

### 为什么成立

当 r 大于真实平方根时，下一步严格下降。算术平均不小于几何平均，取整后仍不小于真实平方根的下取整。因此首次无法下降时就得到答案。

时间复杂度为 `O(log log(x+2) + 1) 次迭代`，辅助空间为 `O(1) 个整数`。

### 边界条件

0 与 1 直接返回。对非完全平方数，若只检查相邻两次是否相等，可能在两个整数之间反复跳动。

### Python 3

```python
class Solution:
    def mySqrt(self, x: int) -> int:
        if x < 2:
            return x
        root = 1 << ((x.bit_length() + 1) // 2)
        while True:
            next_root = (root + x // root) // 2
            if next_root >= root:
                return root
            root = next_root
```

## C++ 与 Java 的实现细节

在 32 位非负整数平方根的有效范围内二分，比较 x 除以中点与中点自身，避免平方溢出。上取整中点使区间能收敛。时间 O(log(x+1))，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int mySqrt(int x) {
        int lo = 0, hi = min(x, 46340);
        while (lo < hi) {
            int mid = lo + (hi - lo + 1) / 2;
            if (mid <= x / mid)
                lo = mid;
            else
                hi = mid - 1;
        }
        return lo;
    }
};
```

### Java

```java
class Solution {
    public int mySqrt(int x) {
        int lo = 0, hi = Math.min(x, 46340);
        while (lo < hi) {
            int mid = lo + (hi - lo + 1) / 2;
            if (mid <= x / mid)
                lo = mid;
            else
                hi = mid - 1;
        }
        return lo;
    }
}
```

## 本地复核

Python 3 通过 2 + 111 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
