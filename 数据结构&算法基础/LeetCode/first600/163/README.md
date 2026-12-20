# 163. 缺失的区间

简单 · 算法 · [原题](https://leetcode.cn/problems/missing-ranges/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../162/README.md) · [下一题](../164/README.md)

给出有序的不重复整数，找出指定上下界内未出现的所有最大连续区间。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0100-0199/0163.Missing%20Ranges/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 按有序元素之间的空档输出闭区间

维护最小的未处理整数。遇到一个实际存在的数时，输出它之前尚未处理的部分，再将起点移到这个数之后。

### 为什么成立

两个相邻已知数之间的整数都缺失，跨越已知数又会包含不应输出的值，因此每段都是不可再合并的最大缺口。

时间复杂度为 `O(n)`，辅助空间为 `O(1)，不计结果`。

### 边界条件

输入为空时整个闭区间都是缺失区间。只有一个数的缺口仍用两个相等的端点表示。

### Python 3

```python
class Solution:
    def findMissingRanges(self, nums, lower, upper):
        ans = []
        p = lower
        for x in nums:
            if p < x:
                ans.append([p, x - 1])
            p = x + 1
        if p <= upper:
            ans.append([p, upper])
        return ans
```

## C++ 与 Java 的实现细节

用 64 位指针记录尚未处理的最小整数，遇到一个更大值就输出中间的缺口。扫描结束再处理右边界，避免最大整数加一溢出。时间 O(n)，除结果外空间 O(1)。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> findMissingRanges(vector<int>& nums, int lower, int upper) {
        vector<vector<int>> ans;
        long long start = lower;
        for (int x : nums) {
            if (start < x) ans.push_back({(int)start, x - 1});
            start = (long long)x + 1;
        }
        if (start <= upper) ans.push_back({(int)start, upper});
        return ans;
    }
};
```

### Java

```java
class Solution {
    public List<List<Integer>> findMissingRanges(int[] nums, int lower, int upper) {
        List<List<Integer>> ans = new ArrayList<>();
        long start = lower;
        for (int x : nums) {
            if (start < x) ans.add(Arrays.asList((int) start, x - 1));
            start = (long) x + 1;
        }
        if (start <= upper) ans.add(Arrays.asList((int) start, upper));
        return ans;
    }
}
```

## 本地复核

Python 3 通过 256 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
