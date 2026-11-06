class Solution:
    def threeSum(self, nums: list[int]) -> list[list[int]]:
        n=len(nums)
        #先排序
        nums.sort()
        ans=[]
        for i in range(n-2):
            target=-nums[i]
            #找两数之和等于-nums[i]的
            left=i+1
            right=n-1
            sum=nums[left]
            while right<n:
                sum+=nums[right]
                while sum<target and left<right:
                    sum+=nums[left]
                    sum-=nums[left]
                    left+=1
                if sum==target:
                    ans.append([nums[i],nums[left],nums[right]])
                right+=1
        return ans



