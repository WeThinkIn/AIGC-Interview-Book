# 259. 较小的三数之和

中等 · 算法 · [原题](https://leetcode.cn/problems/3sum-smaller/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../258/README.md) · [下一题](../260/README.md)

统计和严格小于给定目标的不同下标三元组个数。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0259.3Sum%20Smaller/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 固定首项，整段统计可用的第三项

排序后固定首个元素，另两个位置从剩余两端靠拢。当前和合格时一次计入从左指针之后到右指针之间的所有第三项。

### 为什么成立

第三项改小只会降低总和，因此合格时整段都能计入。若当前和过大，增大第二项也无法使当前第三项合格，可直接舍弃右端。

时间复杂度为 `O(n²)`，辅助空间为 `O(n)，来自排序`。

### 边界条件

等于目标不计数。相同数值来自不同位置时仍按不同下标组合计数。

### Python 3

```python
class Solution:
    def threeSumSmaller(self, nums, target):
        nums.sort()
        ans = 0
        for i, x in enumerate(nums):
            left = i + 1
            right = len(nums) - 1
            while left < right:
                if x + nums[left] + nums[right] < target:
                    ans += right - left
                    left += 1
                else:
                    right -= 1
        return ans
```

## C++ 与 Java 的实现细节

排序后固定首项。若最右候选也让三数和小于目标，当前左端与中间全部候选都可配对，一次增加 r−l。时间 O(n²)，辅助空间由排序栈决定，会重排数组。

### C++

```cpp
class Solution {
public:
    int threeSumSmaller(vector<int>& nums, int target) {
        sort(nums.begin(), nums.end());
        int ans = 0, n = nums.size();
        for (int i = 0; i + 2 < n; i++) {
            int l = i + 1, r = n - 1;
            while (l < r) {
                if ((long long)nums[i] + nums[l] + nums[r] < target) {
                    ans += r - l;
                    l++;
                } else
                    r--;
            }
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int threeSumSmaller(int[] nums, int target) {
        Arrays.sort(nums);
        int ans = 0, n = nums.length;
        for (int i = 0; i + 2 < n; i++) {
            int l = i + 1, r = n - 1;
            while (l < r) {
                if ((long) nums[i] + nums[l] + nums[r] < target) {
                    ans += r - l;
                    l++;
                } else
                    r--;
            }
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 200 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
