# 31. 下一个排列

中等 · 算法 · [原题](https://leetcode.cn/problems/next-permutation/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../30/README.md) · [下一题](../32/README.md)

原地找到字典序紧邻当前排列的下一个排列，若已经最大就回到最小排列。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/next-permutation/submissions/764031278/) | 268/268 | 0 ms | 100.00% | 19 MB | 78.36% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/next-permutation/submissions/764168105/) | 268/268 | 0 ms | 100.00% | 15.4 MB | 80.94% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/next-permutation/submissions/764168170/) | 268/268 | 0 ms | 100.00% | 44.2 MB | 31.59% |

</div>

## 在最靠右的可增位置做最小提升

从右向左找首个 nums[i] 小于 nums[i+1] 的位置。后缀原本非递增，从最右端找到第一个严格大于枢轴的元素并交换，最后反转整个后缀。

### 为什么成立

非递增后缀已经是其元素能组成的最大排列，所以至少要改变它之前的枢轴。选择最小的可行增量后，后缀仍非递增，将其反转为最小序列就得到了紧邻的后继。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

重复值必须严格比较。整段都非递增时没有枢轴，反转整个数组即可。

### Python 3

```python
class Solution:
    def nextPermutation(self, nums):
        i = len(nums) - 2
        while i >= 0 and nums[i] >= nums[i + 1]:
            i -= 1
        if i >= 0:
            j = len(nums) - 1
            while nums[j] <= nums[i]:
                j -= 1
            nums[i], nums[j] = nums[j], nums[i]
        lo, hi = i + 1, len(nums) - 1
        while lo < hi:
            nums[lo], nums[hi] = nums[hi], nums[lo]
            lo += 1
            hi -= 1
```

## C++ 与 Java 的实现细节

C++ 直接使用标准库 next_permutation。Java 手动找最右上升位，交换最小可增量，再把后缀翻成升序。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    void nextPermutation(vector<int>& nums) { next_permutation(nums.begin(), nums.end()); }
};
```

### Java

```java
class Solution {
    public void nextPermutation(int[] nums) {
        int k = nums.length - 2;
        while (k >= 0 && nums[k] >= nums[k + 1]) k--;
        if (k >= 0) {
            int j = nums.length - 1;
            while (nums[j] <= nums[k]) j--;
            int t = nums[k];
            nums[k] = nums[j];
            nums[j] = t;
        }
        for (int l = k + 1, r = nums.length - 1; l < r; l++, r--) {
            int t = nums[l];
            nums[l] = nums[r];
            nums[r] = t;
        }
    }
}
```

## 本地复核

Python 3 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
