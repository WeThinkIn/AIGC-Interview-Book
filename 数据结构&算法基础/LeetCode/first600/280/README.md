# 280. 摆动排序

中等 · 算法 · [原题](https://leetcode.cn/problems/wiggle-sort/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../279/README.md) · [下一题](../281/README.md)

原地重排数组，使数值按不大于、不小于交替摆动。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0280.Wiggle%20Sort/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 逐对修正峰谷方向

从第二项开始，奇数下标应形成峰，偶数下标应形成谷。当前一对方向不符时交换两项。

### 为什么成立

把较大值移到峰位时，之前峰位另一侧的条件只会更容易满足。把较小值移到谷位同理，所以从左到右修正无需回退。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

相等元素满足两个方向的非严格条件，单元素保持原样。

### Python 3

```python
class Solution:
    def wiggleSort(self, nums):
        for i in range(1, len(nums)):
            if (i % 2 and nums[i] < nums[i - 1]) or (
                i % 2 == 0 and nums[i] > nums[i - 1]
            ):
                nums[i], nums[i - 1] = nums[i - 1], nums[i]
```

## C++ 与 Java 的实现细节

从第二个数开始，奇数位置应为局部高点，偶数位置应为局部低点。若当前关系错误就交换相邻两数，交换只会加强前一个已满足的不等式。时间 O(n)，空间 O(1)，原地完成。

### C++

```cpp
class Solution {
public:
    void wiggleSort(vector<int>& nums) {
        for (int i = 1; i < nums.size(); i++)
            if (i % 2 ? nums[i] < nums[i - 1] : nums[i] > nums[i - 1]) swap(nums[i], nums[i - 1]);
    }
};
```

### Java

```java
class Solution {
    public void wiggleSort(int[] nums) {
        for (int i = 1; i < nums.length; i++)
            if (i % 2 == 1 ? nums[i] < nums[i - 1] : nums[i] > nums[i - 1]) {
                int tmp = nums[i];
                nums[i] = nums[i - 1];
                nums[i - 1] = tmp;
            }
    }
}
```

## 本地复核

Python 3 通过 1093 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
