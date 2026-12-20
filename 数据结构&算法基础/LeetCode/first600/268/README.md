# 268. 丢失的数字

简单 · 算法 · [原题](https://leetcode.cn/problems/missing-number/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../267/README.md) · [下一题](../269/README.md)

从零到 n 的互异整数中恰好少一个，找出缺失值。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/missing-number/submissions/764043392/) | 122/122 | 2 ms | 72.40% | 20.1 MB | 79.52% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 完整等差数列的和减去实有总和

由数组长度得到范围上界，计算完整序列的等差和，再减去数组所有元素之和。

### 为什么成立

每个已出现的数在两项中各贡献一次并相互抵消，仅缺失值出现在完整序列一侧。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

缺少零时差值也为零。该公式依赖元素互异且只缺一个值。

### Python 3

```python
class Solution:
    def missingNumber(self, nums):
        n = len(nums)
        return n * (n + 1) // 2 - sum(nums)
```

## C++ 与 Java 的实现细节

让完整下标区间与输入值逐个异或，多出的末端下标先放入累加器。重复值互相抵消，最终只剩缺失项。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int missingNumber(vector<int>& nums) {
        int missing = nums.size();
        for (int i = 0; i < nums.size(); i++)
            missing ^= i ^ nums[i];
        return missing;
    }
};
```

### Java

```java
class Solution {
    public int missingNumber(int[] nums) {
        int missing = nums.length;
        for (int i = 0; i < nums.length; i++)
            missing ^= i ^ nums[i];
        return missing;
    }
}
```

## 本地复核

Python 3 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
