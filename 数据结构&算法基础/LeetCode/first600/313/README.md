# 313. 超级丑数

中等 · 算法 · [原题](https://leetcode.cn/problems/super-ugly-number/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../312/README.md) · [下一题](../314/README.md)

给定允许的全部质因子，求只含这些因子的第 n 个正整数。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/super-ugly-number/submissions/764044308/) | 87/87 | 478 ms | 63.92% | 22.6 MB | 79.75% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/super-ugly-number/submissions/764159049/) | 87/87 | 284 ms | 84.38% | 22.8 MB | 65.00% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 合并各质数倍数构成的有序序列

从 1 开始，给每个质数维护一个已生成序列上的游标。各质数分别乘以当前所指的值，取最小乘积作为下一项，并移动所有命中的游标。

### 为什么成立

任一大于一的合法数都能除去一个允许的质因子得到更小的合法数。由此它必然出现在某个倍数序列中，按最小候选合并即可依序生成。

时间复杂度为 `O(nk)，k 为质数个数`，辅助空间为 `O(n+k)`。

### 边界条件

多个质数可能产生同一乘积，例如 2×3 和 3×2。必须同时推进它们，以免重复计数。

### Python 3 · 基础解

```python
class Solution:
    def nthSuperUglyNumber(self, n, primes):
        ugly = [1] * n
        ptr = [0] * len(primes)
        values = primes[:]
        for i in range(1, n):
            x = min(values)
            ugly[i] = x
            for j, y in enumerate(values):
                if y == x:
                    ptr[j] += 1
                    values[j] = primes[j] * ugly[ptr[j]]
        return ugly[-1]
```

## 用堆合并质因子的倍数流

每个质数对应一列递增候选，第一项是它自己。堆顶给出当前最小候选，输出后仅让该列乘上下一个已生成的数。

每个非一的目标数都能除去一个允许的质因子得到更小的目标数，因此一定出现在某一列。合并后的相同候选会连续出现，只写入第一次即可。

时间为 O(k+M log(k+1))，k 为质数个数，M 为含重复项的出堆次数，辅助空间为 O(n+k)。第一项为一。相同的值可能由多个质因子产生，必须推进所有命中过的列，但只保留一个结果。

### Python 3 · 对照解

```python
from heapq import heapify, heapreplace


class Solution:
    def nthSuperUglyNumber(self, n, primes):
        a = [1]
        q = [(p, p, 0) for p in primes]
        heapify(q)
        while len(a) < n:
            x, p, i = q[0]
            if x != a[-1]:
                a.append(x)
            heapreplace(q, (p * a[i + 1], p, i + 1))
        return a[-1]
```

## C++ 与 Java 的实现细节

每个质因子对应一条有序乘积序列。只有上轮取到的序列才更新乘积，所有并列序列一起前移。乘法提升到 64 位。m 个因子时耗时 O(nm)，空间 O(n+m)。

### C++

```cpp
class Solution {
public:
    int nthSuperUglyNumber(int n, vector<int>& primes) {
        int m = primes.size();
        vector<int> at(m), a(n);
        vector<long long> next(m, 1);
        a[0] = 1;
        for (int i = 1; i < n; i++) {
            long long best = INT_MAX;
            for (int j = 0; j < m; j++) {
                if (next[j] == a[i - 1]) next[j] = (long long)primes[j] * a[at[j]++];
                best = min(best, next[j]);
            }
            a[i] = (int)best;
        }
        return a[n - 1];
    }
};
```

### Java

```java
class Solution {
    public int nthSuperUglyNumber(int n, int[] primes) {
        int m = primes.length;
        int[] at = new int[m], a = new int[n];
        long[] next = new long[m];
        Arrays.fill(next, 1);
        a[0] = 1;
        for (int i = 1; i < n; i++) {
            long best = Integer.MAX_VALUE;
            for (int j = 0; j < m; j++) {
                if (next[j] == a[i - 1]) next[j] = (long) primes[j] * a[at[j]++];
                best = Math.min(best, next[j]);
            }
            a[i] = (int) best;
        }
        return a[n - 1];
    }
}
```

## 本地复核

基础解 通过 2 + 75 组、对照解 通过 2 + 75 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
