# 421. 数组中两个数的最大异或值

中等 · 算法 · [原题](https://leetcode.cn/problems/maximum-xor-of-two-numbers-in-an-array/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../420/README.md) · [下一题](../422/README.md)

求数组中两数按位异或能得到的最大值。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/maximum-xor-of-two-numbers-in-an-array/submissions/764048836/) | 46/46 | 1084 ms | 85.38% | 66.8 MB | 54.97% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 逐位试探异或结果的最高可行前缀

从最高位往低位扩展答案前缀，每次先尝试在最低端补一。收集当前长度的全部数字前缀，查找是否存在一对异或等于候选。

### 为什么成立

给定 x 和候选 t，另一个前缀必须是 x 异或 t。高位为一带来的收益超过之后所有低位的总和，因此只要可行就应当保留。

时间复杂度为 `期望 O(nB)`，辅助空间为 `O(n)`。

### 边界条件

B 为最大数字占用的二进制位数。所有数为零时无需进入循环。

### Python 3

```python
class Solution:
    def findMaximumXOR(self, nums):
        bound = max(nums)
        answer = 0
        for shift in range(bound.bit_length() - 1, -1, -1):
            candidate = (answer << 1) | 1
            prefixes = {x >> shift for x in nums}
            answer = (
                candidate
                if any((x ^ candidate) in prefixes for x in prefixes)
                else candidate - 1
            )
        return answer
```

## C++ 与 Java 的实现细节

从最高有效位向下尝试让答案当前位为一。若已见前缀能与当前前缀异或得到该候选，则保留这一位。每轮只存掩码截取后的值，32 位非负数上期望时间 O(31n)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    int findMaximumXOR(vector<int>& nums) {
        int ans = 0, mask = 0;
        unordered_set<int> seen;
        seen.reserve(nums.size());
        for (int bit = 30; bit >= 0; bit--) {
            mask |= 1 << bit;
            int candidate = ans | (1 << bit);
            seen.clear();
            for (int x : nums) {
                int value = x & mask;
                if (seen.count(value ^ candidate)) {
                    ans = candidate;
                    break;
                }
                seen.insert(value);
            }
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int findMaximumXOR(int[] nums) {
        int ans = 0, mask = 0;
        Set<Integer> seen = new HashSet<>();
        for (int bit = 30; bit >= 0; bit--) {
            mask |= 1 << bit;
            int candidate = ans | (1 << bit);
            seen.clear();
            for (int x : nums) {
                int value = x & mask;
                if (seen.contains(value ^ candidate)) {
                    ans = candidate;
                    break;
                }
                seen.add(value);
            }
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 2 + 90 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
