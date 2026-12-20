# 600. 不含连续1的非负整数

困难 · 算法 · [原题](https://leetcode.cn/problems/non-negative-integers-without-consecutive-ones/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../599/README.md)

统计从零到 n 的整数中，二进制没有相邻两个一的数量。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/non-negative-integers-without-consecutive-ones/submissions/764149214/) | 527/527 | 0 ms | 100.00% | 19.1 MB | 80.43% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按首次低于上界的二进制位分类

预先算出每个长度的合法位串数。高位向低位扫描 n，每遇到一，就把这一位改成零，累加其后任意合法后缀的数量。

### 为什么成立

合法位串按起始零或一零分类得到斐波那契递推。每个小于 n 的合法数恰有一个首次变小的位置，因此只会计一次。上界出现连续一后，其相等前缀不再可行。

时间复杂度为 `O(log n)`，辅助空间为 `O(log n)`。

### 边界条件

补前导零可以统一串长。若上界本身合法，最后还要把它计入。

### Python 3

```python
class Solution:
    def findIntegers(self, n):
        width = n.bit_length()
        ways = [1, 2]
        for _ in range(2, width):
            ways.append(ways[-1] + ways[-2])
        answer = 0
        prev = 0
        for i in range(width - 1, -1, -1):
            if n & (1 << i):
                answer += ways[i]
                if prev:
                    return answer
                prev = 1
            else:
                prev = 0
        return answer + 1
```

## C++ 与 Java 的实现细节

长度为 i 的合法二进制串按开头为 0 或 10 递推。从高位扫描 n，当前位为 1 时把改成 0 后的所有合法后缀一次计入。若连续两位为 1 就终止，否则最后还要计入 n 自身。时间 O(log n)，定长整数只需 31 项表。

### C++

```cpp
class Solution {
public:
    int findIntegers(int n) {
        int dp[31] = {1, 2};
        for (int i = 2; i <= 30; i++)
            dp[i] = dp[i - 1] + dp[i - 2];
        int ans = 0;
        bool last = false;
        for (int i = 30; i >= 0; i--) {
            if ((n & (1 << i)) == 0) {
                last = false;
                continue;
            }
            ans += dp[i];
            if (last) return ans;
            last = true;
        }
        return ans + 1;
    }
};
```

### Java

```java
class Solution {
    public int findIntegers(int n) {
        int[] dp = new int[31];
        dp[0] = 1;
        dp[1] = 2;
        for (int i = 2; i <= 30; i++)
            dp[i] = dp[i - 1] + dp[i - 2];
        int ans = 0;
        boolean last = false;
        for (int i = 30; i >= 0; i--) {
            if ((n & (1 << i)) == 0) {
                last = false;
                continue;
            }
            ans += dp[i];
            if (last) return ans;
            last = true;
        }
        return ans + 1;
    }
}
```

## 本地复核

Python 3 通过 3 + 50 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
