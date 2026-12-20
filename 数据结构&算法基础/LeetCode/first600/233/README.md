# 233. 数字 1 的个数

困难 · 算法 · [原题](https://leetcode.cn/problems/number-of-digit-one/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../232/README.md) · [下一题](../234/README.md)

统计从零到给定上界的所有整数中数字一的出现次数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/number-of-digit-one/submissions/764039938/) | 38/38 | 0 ms | 100.00% | 19.1 MB | 56.16% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 把每个十进制位的计数拆成整周期和尾段

对当前位权 p，每连续 10p 个从零对齐的数就有 p 次出现一。末尾不足一整段的部分，只有偏移位于 [p,2p) 内的数才贡献一次。

### 为什么成立

逐位统计时每一个数字一恰好属于一个位权。完整周期和不足一个周期的尾段覆盖从零开始的全部 n+1 个数，因此相加得到总次数。

时间复杂度为 `O(log(n+1))`，辅助空间为 `O(1)`。

### 边界条件

使用 num+1 做长度能避免漏掉上界本身。尾段贡献最少为零、最多为当前位权。

### Python 3

```python
class Solution:
    def countDigitOne(self, num):
        place = 1
        answer = 0
        while place <= num:
            blocks, tail = divmod(num + 1, place * 10)
            answer += blocks * place + min(place, max(0, tail - place))
            place *= 10
        return answer
```

## C++ 与 Java 的实现细节

十进制每一位都以十倍位权为周期。完整周期各贡献一个位权，尾段再把超过该位起点的长度限制在零到位权之间。中间量使用 64 位，时间 O(log n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int countDigitOne(int n) {
        long long ans = 0;
        for (long long w = 1; w <= n; w *= 10) {
            long long rem = n % (10 * w);
            ans += n / (10 * w) * w;
            if (rem >= w) ans += min(w, rem - w + 1);
        }
        return (int)ans;
    }
};
```

### Java

```java
class Solution {
    public int countDigitOne(int n) {
        long ans = 0;
        for (long w = 1; w <= n; w *= 10) {
            long rem = n % (10 * w);
            ans += n / (10 * w) * w;
            if (rem >= w) ans += Math.min(w, rem - w + 1);
        }
        return (int) ans;
    }
}
```

## 本地复核

Python 3 通过 2 + 70 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
