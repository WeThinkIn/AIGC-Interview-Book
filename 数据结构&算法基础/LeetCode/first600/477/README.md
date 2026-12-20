# 477. 汉明距离总和

中等 · 算法 · [原题](https://leetcode.cn/problems/total-hamming-distance/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../476/README.md) · [下一题](../478/README.md)

求数组中所有无序整数对之间汉明距离的总和。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/total-hamming-distance/submissions/764051522/) | 46/46 | 145 ms | 73.98% | 20.4 MB | 82.93% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 对每一位分别统计不同的数对

按二进制位分开处理。每一位先统计值为一的元素数目，再乘以值为零的元素数目，累加各位贡献。

### 为什么成立

任意数对在某一位上不同，等价于从这一位的一组和零组各选一个元素。乘积已经对每个无序对准确计数一次。

时间复杂度为 `O(wn)，w 为最大有效位宽`，辅助空间为 `O(1)`。

### 边界条件

无需再乘二或除二。全为零时没有有效位，答案直接为零。

### Python 3

```python
class Solution:
    def totalHammingDistance(self, nums):
        n = len(nums)
        ans = 0
        for i in range(max(nums).bit_length()):
            ones = sum((x >> i) & 1 for x in nums)
            ans += ones * (n - ones)
        return ans
```

## C++ 与 Java 的实现细节

每一位有 c 个一，另外 n−c 个零，该位的不同数对正好有 c(n−c) 个。分位累计，无须枚举数对。按题面非负值计算，时间 O(31n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int totalHammingDistance(vector<int>& nums) {
        int ans = 0;
        for (int i = 0; i < 31; i++) {
            int c = 0;
            for (int x : nums)
                c += (x >> i) & 1;
            ans += c * ((int)nums.size() - c);
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int totalHammingDistance(int[] nums) {
        int ans = 0;
        for (int i = 0; i < 31; i++) {
            int c = 0;
            for (int x : nums)
                c += (x >> i) & 1;
            ans += c * ((int) nums.length - c);
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
